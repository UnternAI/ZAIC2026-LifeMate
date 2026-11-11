from __future__ import annotations

import copy
import dataclasses
from typing import TYPE_CHECKING
from typing import Any

import modules.datagen.runtime.identity as ids
from modules.datagen.sources.base import SYS
from modules.datagen.sources.base import PlanRow
from modules.datagen.sources.base import Rejection
from modules.datagen.sources.base import case_asr_gates
from modules.datagen.sources.base import ladder_from_cfg
from modules.datagen.sources.base import plan_row
from modules.datagen.sources.base import put_case
from modules.datagen.sources.base import train_case
from modules.datagen.sources.base import train_samples
from modules.datagen.sources.base import with_speech
from modules.datagen.sources.train import pilot_subset
from modules.datagen.sources.train import tracks_for
import modules.datagen.checks.episode.registry as registry
from modules.datagen.runtime.storage.episode_store.db import LedgerError
from modules.datagen.sources.curriculum.blueprint import FeedbackIssue
from modules.datagen.agents.native.writers import WriterCtx
from modules.datagen.agents.native.writers import restyle
from modules.datagen.agents.native.writers import run_author
from modules.datagen.contracts.episodes.work import Behaviour
from modules.datagen.contracts.episodes.work import CaseSpec
from modules.datagen.contracts.episodes.work import EnvSpec
from modules.datagen.contracts.episodes.work import PublicSession
from modules.datagen.contracts.episodes.work import Track

if TYPE_CHECKING:
    from modules.datagen.contracts.native import GateResult
    from modules.datagen.pipelines.native.runner import RunCtx
    from modules.datagen.agents.native.solver import Rung
    from modules.datagen.contracts.episodes.gen import RestyleGen
    from modules.datagen.world.rename import RenameMap

MESSAGE_KEYS = ("error", "message")


def c1_accepted(ctx: RunCtx, sid: str) -> bool:

    pid = ids.plan_id(ctx.recipe.digest(), "c1", sid, 0)
    try:
        return bool(ctx.ledger.slot_fields(pid).get("accepted_attempts"))
    except LedgerError:
        return False


def shown_history(history: tuple[dict, ...], rmap: RenameMap) -> tuple[dict, ...]:

    out = []
    for t in history:
        t = copy.deepcopy(t)
        if t.get("role") == "assistant":
            calls = t.get("tool_calls") or []
            t["tool_calls"] = [
                dict(
                    zip(
                        ("name", "arguments"),
                        rmap.to_shown_call(c["name"], c.get("arguments") or {}),
                    )
                )
                for c in calls
            ]
            results = t.get("tool_results") or []
            for c, r in zip(calls, results):
                for k in MESSAGE_KEYS:
                    if isinstance(r, dict) and isinstance(r.get(k), str):
                        r[k] = rmap.shown_text(r[k], c["name"])
            t["tool_results"] = results
        out.append(t)
    return tuple(out)


def shown_context(context: dict, rmap: RenameMap) -> dict:
    ctx = copy.deepcopy(context)
    ctx["installed_apps"] = {
        rmap.apps.get(a, a): {
            **v,
            "tools": [rmap.tools.get(t, t) for t in v.get("tools", [])],
        }
        for a, v in context["installed_apps"].items()
    }
    return ctx


def restyle_issues(gen: RestyleGen, entry: dict) -> list[FeedbackIssue]:

    tools = {
        t["name"]: set(t["parameters"].get("properties", {})) for t in entry["tools"]
    }
    got = [t.name for t in gen.tools]
    out = []
    if sorted(got) != sorted(tools):
        out.append(
            FeedbackIssue(
                code="tool_names",
                message=f"describe exactly these tools once each: {sorted(tools)}",
            )
        )
    for t in gen.tools:
        extra = set(t.params) - tools.get(t.name, set())
        if extra:
            out.append(
                FeedbackIssue(
                    code="param_names",
                    message=f"{t.name} has no parameters {sorted(extra)}",
                    where=t.name,
                )
            )
    if not gen.app_description.strip() or any(
        not t.description.strip() for t in gen.tools
    ):
        out.append(
            FeedbackIssue(
                code="empty_description", message="every description must be non-empty"
            )
        )
    return out


def apply_restyle(entry: dict, gen: RestyleGen) -> dict:
    out = copy.deepcopy(entry)
    out["description"] = gen.app_description
    by_name = {t.name: t for t in gen.tools}
    for tool in out["tools"]:
        g = by_name[tool["name"]]
        tool["description"] = g.description
        for p, desc in g.params.items():
            tool["parameters"]["properties"][p]["description"] = desc
    return out


class RenameVariants:
    kind = "c3"

    def __init__(self, cfg: Any):
        self.cfg = cfg

    def plan(self, ctx: RunCtx, pilot: int | None) -> list[PlanRow]:
        samples, n = train_samples(), self.cfg.cases.c3.variants
        rows = []
        for sid in sorted(ctx.splits.allowed_ids):
            tracks, prio = (
                tracks_for(self.cfg, ctx, samples[sid]),
                int(c1_accepted(ctx, sid)),
            )
            rows += [
                plan_row(ctx, "c3", f"v{v}", f"{sid}#v{v}", tracks, prio)
                for v in range(n)
            ]
        return pilot_subset(rows, pilot, ctx.recipe.digest(), "c3_pilot")


    def ladder(self, case: CaseSpec, track: Track) -> tuple[Rung, ...]:
        return ladder_from_cfg(self.cfg)

    def required_gates(self, case: CaseSpec, behaviour: Behaviour) -> tuple[str, ...]:
        return registry.required_for(case.kind, behaviour)

    def external_gates(
        self, case: CaseSpec, track: Track, ctx: RunCtx
    ) -> dict[str, GateResult]:
        return case_asr_gates(case, track, ctx.blobs)
