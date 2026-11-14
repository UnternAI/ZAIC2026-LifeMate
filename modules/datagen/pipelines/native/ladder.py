from __future__ import annotations

from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

import modules.datagen.runtime.identity as ids
from modules.datagen.contracts.native import GateResult
from modules.datagen.contracts.native import RejectKind
from modules.datagen.contracts.native import canonical_bytes
from modules.datagen.checks.episode import GateCtx
import modules.datagen.checks.episode.registry as registry
from modules.datagen.runtime.episode.adapter import render_spec
from modules.datagen.graphs.native_episode import EpisodeIO
from modules.datagen.runtime.providers.base import TokenUsage
from modules.datagen.agents.native.solver import Role
from modules.datagen.agents.native.solver import Rung
from modules.datagen.agents.native.solver import SolveCtx
from modules.datagen.agents.native.solver import blind_attempt
from modules.datagen.contracts.episodes.persist import AttemptRow
from modules.datagen.contracts.episodes.work import LiveEnv
from modules.datagen.contracts.episodes.work import RoundCapture
from modules.datagen.contracts.episodes.work import Rollout
from modules.datagen.contracts.episodes.work import Track
from modules.datagen.contracts.episodes.work import Turn

if TYPE_CHECKING:
    from modules.datagen.sources.base import CaseSource
    from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
    from modules.datagen.pipelines.native.runner import RunCtx
    from modules.datagen.contracts.episodes.work import CaseSpec


DEFERRED = frozenset(
    {"REPLAY_HASH", "ROW_TOKENS", "RENDER_PIN", "CRITIC_AGREE", "BLIND_BYTES", "REVIEW"}
)
HARD_TAG = "hard"
RESCUE_TAG = "rescue"


@dataclass(frozen=True)
class SolveResult:
    accepted: Rollout | None
    attempts: tuple[str, ...]
    gates: tuple[tuple[GateResult, ...], ...]
    hard: bool
    terminals: tuple[str, ...] = ()
    reject_kind: RejectKind | None = None
    reasons: tuple[str, ...] = ()


def budget_key(kind: str, track: str, role: str = "solver") -> str:

    if role in ("rescue", "audit"):
        return "rescue"
    return "c6" if kind == "c2" and track == "asr" else kind


def case_role(case: CaseSpec) -> Role:

    return "rescue" if RESCUE_TAG in case.tags else "solver"


def required_gates(src: CaseSource, case: CaseSpec, track: Track) -> tuple[str, ...]:

    beh = case.gold.behaviour
    from modules.datagen.checks.episode.asr import NAME as ASR_READ_RECOVERY, TAG as ASR_RECOVERY_TAG

    return tuple(
        dict.fromkeys(
            [
                *src.required_gates(case, beh),
                *registry.required_for(
                    case.kind,
                    beh,
                    track=track,
                    gates=getattr(getattr(src, "cfg", None), "gates", None),
                ),
                *([ASR_READ_RECOVERY] if track == "asr" and ASR_RECOVERY_TAG in getattr(case, "tags", ()) else []),
            ]
        )
    )


def make_env(ctx: RunCtx, case: CaseSpec) -> LiveEnv:

    from modules.datagen.world.rename import RenameMap
    from modules.datagen.world.state import WorldSpec

    e = case.env
    if e.kind == "train":
        return ctx.rt.train_env(e.train_id)
    if e.kind == "synth":
        return ctx.rt.synth_env(
            case.case_id,
            WorldSpec.model_validate(ctx.blobs.get_json(e.world_sha)),
            e.installed,
        )
    return ctx.rt.alias_env(e.train_id, RenameMap(**ctx.blobs.get_json(e.rename_sha)))


def gate_ctx(ctx: RunCtx, case: CaseSpec, **extra: Any) -> GateCtx:

    alias: dict[str, Any] = {}
    if case.env.kind == "alias":
        from modules.datagen.world.rename import RenameMap

        rmap = RenameMap(**ctx.blobs.get_json(case.env.rename_sha))
        alias = {
            "to_real": rmap.to_real_view,
            "real_catalog": ctx.rt.catalog_for(case.env.installed)
            if case.env.installed
            else ctx.rt.catalog,
        }
    return GateCtx(
        **{
            "cfg": ctx.cfg.gates,
            "blobs": ctx.blobs,
            "served_models": dict(ctx.recipe.served_models),
            "token_count": ctx.renderer().count_tokens,
            "deny": ctx.deny,
            **ctx.gate_extra,
            **alias,
            **extra,
        }
    )


def _solver_prompt(prompts: Any, track: Track) -> str:

    base = prompts["teacher_solver"]
    speech = prompts.get("teacher_solver_speech") if track == "asr" else None
    return base.rstrip("\n") + "\n\n" + speech if speech else base


def solve_ctx(
    ctx: RunCtx, case: CaseSpec, track: Track, *, role: Role | None = None
) -> SolveCtx:

    cfg = ctx.cfg
    role = role or case_role(case)
    io = EpisodeIO(
        ledger=ctx.ledger,
        blobs=ctx.blobs,
        gctx=gate_ctx(ctx, case),
        turn_gates=registry.turn_gates(cfg.gates),
        soft_turn_gates=registry.soft_turn_gates(cfg.gates),
        llm=ctx.renderer(),
    )
    return SolveCtx(
        providers=ctx.providers,
        specs={t: render_spec(cfg, t, "infer") for t in ("text", "asr")},
        io=io,
        tok=ctx.tok,
        solver_prompt=_solver_prompt(ctx.prompts, track),
        critic_prompt=ctx.prompts["critic"],
        critic_profile=cfg.roles.critic.provider,
        critic_effort=cfg.roles.critic.effort,
        rationale_mode=cfg.roles.rationale_mode,
        max_tokens=cfg.roles.solver_max_tokens,
        budget_case=budget_key(case.kind, track, role),
        role=role,
        before_send=ctx.before_send,
        solver_rules=getattr(cfg.roles, "solver_rules", None),
    )


def rollout_from_dict(d: dict) -> Rollout:

    turns = tuple(
        Turn(
            **{
                **t,
                "resample_reasons": tuple(t["resample_reasons"]),
                "usage": TokenUsage(**t["usage"]) if t["usage"] else None,
            }
        )
        for t in d["turns"]
    )
    return Rollout(
        **{
            **d,
            "turns": turns,
            "captures": tuple(RoundCapture(**c) for c in d["captures"]),
            "env_calls": tuple(d["env_calls"]),
        }
    )


def load_rollout(blobs: BlobStore, sha: str) -> Rollout:
    return rollout_from_dict(blobs.get_json(sha))


def _check_drift(ctx: RunCtx, rollout: Rollout) -> None:

    pin = ctx.recipe.served_models.get(rollout.profile)
    if pin is None:
        return
    seen = sorted(
        {
            t.served_model or ""
            for t in rollout.turns
            if t.thinking_source.startswith("teacher") and t.served_model != pin
        }
    )
    if seen and ctx.cfg.budget.on_model_drift == "halt":
        ctx.halt_now(f"model_drift:{rollout.profile}", {"pin": pin, "served": seen})


async def run_attempt(
    ctx: RunCtx,
    case: CaseSpec,
    track: Track,
    rung: Rung,
    k: int,
    *,
    plan_id: str,
    attempt_id: str,
    rung_index: int,
    role: Role,
    external: Mapping[str, GateResult],
    prefix: tuple[Sequence[str], Sequence[str]] = ((), ()),
) -> tuple[Rollout, tuple[GateResult, ...]]:

    ctx.ledger.bind_attempt(attempt_id, plan_id)
    sctx = solve_ctx(ctx, case, track, role=role)
    rollout = await blind_attempt(
        case.public,
        track,
        rung,
        k,
        make_env(ctx, case),
        sctx,
        attempt_id,
        rung_index=rung_index,
        prefix=prefix[0],
        prefix_sha1=prefix[1],
    )
    from modules.datagen.checks.episode.rc2 import enabled, select_masks, wire_gate

    if enabled(ctx.cfg.gates):
        from modules.datagen.agents.prompts.router import routed_variant

        rollout = select_masks(case, rollout, wire=wire_gate(ctx.cfg.gates), variant=routed_variant(ctx.prompts.get("teacher_solver")))
    gctx = gate_ctx(ctx, case, external=dict(external))
    results = tuple(
        r for r in registry.evaluate(case, rollout, gctx) if r.name not in DEFERRED
    )
    ref = ctx.blobs.put(canonical_bytes(rollout), "rollout")
    with ctx.ledger.transaction():
        ctx.ledger.record_attempt(
            ref,
            AttemptRow(
                attempt_id=attempt_id,
                plan_id=plan_id,
                case=case.kind,
                track=track,
                rung=rung_index,
                k=k,
                role=role,
                profile=rollout.profile,
                terminal=rollout.terminal,
                final_hash=rollout.final_hash,
            ),
        )
        ctx.ledger.record_gates(attempt_id, results)
    _check_drift(ctx, rollout)
    return rollout, results


async def audit_attempt(
    case: CaseSpec,
    track: Track,
    ctx: RunCtx,
    *,
    plan_id: str,
    external: Mapping[str, GateResult],
) -> Rollout:

    a = ctx.cfg.roles.audit
    aid = ids.attempt_id(case.case_id, track, 0, 0) + AUDIT_SUFFIX
    rollout, _ = await run_attempt(
        ctx,
        case,
        track,
        Rung(a.provider, a.effort, 1),
        0,
        plan_id=plan_id,
        attempt_id=aid,
        rung_index=0,
        role="audit",
        external=external,
    )
    return rollout
