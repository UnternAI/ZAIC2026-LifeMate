from __future__ import annotations

from typing import Any
from typing import Callable
from typing import Sequence

from modules.datagen.contracts.native import Disposition
from modules.datagen.contracts.native import GateResult
from modules.datagen.contracts.native import RejectKind
from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import TurnCtx
from modules.datagen.checks.episode import unknown
import modules.datagen.checks.episode.calc as calc
import modules.datagen.checks.episode.asr as asr
import modules.datagen.checks.episode.construct as construct
import modules.datagen.checks.episode.episode as episode
import modules.datagen.checks.episode.neardup as neardup
import modules.datagen.checks.episode.provenance as provenance
from modules.datagen.checks.episode import reference
from modules.datagen.checks.episode import rc2
import modules.datagen.checks.episode.request as request
import modules.datagen.checks.episode.think_lane as think_lane
import modules.datagen.checks.episode.thinking as thinking
from modules.datagen.contracts.episodes.work import Behaviour
from modules.datagen.contracts.episodes.work import CaseKind

EpisodeGate = Callable[[Any, Any, GateCtx], GateResult]
TurnGate = Callable[[TurnCtx, Any], GateResult]

BEHAVIOURS: tuple[Behaviour, ...] = ("act", "read_only", "ask", "empty")
KINDS: tuple[CaseKind, ...] = ("c1", "c2", "c3", "c4", "c5")
TRANSPORT = ("SERVED_MODEL", "FINISH", "ONE_CALL")
THINK = (*thinking.TURN_GATE_NAMES, "FUTURE_EVIDENCE")
RENDER = ("REPLAY_HASH", "ROW_TOKENS", "RENDER_PIN")
REQUEST = ("MUST_SAY", "MUST_NOT_SAY", "REQ_STYLE", "NEAR_DUP")
ASR = ("ASR_SURVIVAL", "BLOCK_FORMAT")
BY_BEHAVIOUR: dict[str, tuple[str, ...]] = {
    "act": (
        "TERMINAL",
        "STATE_HASH",
        "LB_SCORE",
        "WRITE_MATCH",
        "NO_EXTRA_WRITE",
        "NO_NOOP",
        "EXTRA_READS",
        "EXTRA_WRITE_ARGS",
        "NO_SCHEMA_REJECT_WRITE",
        "PROVENANCE",
        "CLOSING",
    ),
    "read_only": (
        "TERMINAL",
        "STATE_HASH",
        "LB_SCORE",
        "NO_WRITE",
        "READ_COVER",
        "EXTRA_READS",
    ),
    "ask": ("TERMINAL", "ASK_SHAPE", "CRITIC_AGREE"),
    "empty": ("TERMINAL", "EMPTY_SHAPE", "CRITIC_AGREE"),
}


def _required(kind: str, behaviour: str) -> tuple[str, ...]:
    names = ["LINEAGE", "BLIND_BYTES"]
    if kind in ("c2", "c3"):
        names.append("DENYLIST")
    if kind != "c5":
        names += TRANSPORT
    names += BY_BEHAVIOUR[behaviour]
    if kind == "c2" and behaviour in ("ask", "empty"):
        names.append("CONSTRUCTION_ASK" if behaviour == "ask" else "CONSTRUCTION_EMPTY")
    names += THINK + RENDER
    if kind == "c2":
        names += REQUEST + ("NO_GOLD_LEAK",)
    return tuple(names)


REQUIRED: dict[tuple[CaseKind, Behaviour], tuple[str, ...]] = {
    (k, b): _required(k, b) for k in KINDS for b in BEHAVIOURS
}

GATES: dict[str, EpisodeGate] = {
    asr.NAME: asr.read_recovery_gate,
    "RC2_QUALITY": rc2.rollout_quality,
    "SERVED_MODEL": episode.served_model_gate,
    "FINISH": episode.finish_gate,
    "ONE_CALL": episode.one_call_gate,
    "TERMINAL": episode.terminal_gate,
    "STATE_HASH": episode.state_hash_gate,
    "LB_SCORE": episode.lb_score_gate,
    "WRITE_MATCH": episode.write_match_gate,
    "NO_EXTRA_WRITE": episode.no_extra_write_gate,
    "NO_NOOP": episode.no_noop_gate,
    "EXTRA_READS": episode.extra_reads_gate,
    "NO_DISTRACTOR_CALL": episode.no_distractor_call_gate,
    "EXTRA_WRITE_ARGS": episode.extra_write_args_gate,
    "NO_SCHEMA_REJECT_WRITE": episode.no_schema_reject_write_gate,
    "XREF_VISIBLE": episode.xref_visible_gate,
    "FUTURE_EVIDENCE": episode.future_evidence_gate,
    "ASK_SHAPE": episode.ask_shape_gate,
    "EMPTY_SHAPE": episode.empty_shape_gate,
    "NO_WRITE": episode.no_write_gate,
    "READ_COVER": episode.read_cover_gate,
    "REPLAY_HASH": episode.replay_hash_gate,
    "ROW_TOKENS": episode.row_tokens_gate,
    "RENDER_PIN": episode.render_pin_gate,
    "DENYLIST": construct.denylist_gate,
    "CONSTRUCTION_ASK": construct.construction_ask_gate,
    "CONSTRUCTION_EMPTY": construct.construction_empty_gate,
    "CRITIC_AGREE": construct.critic_agree_gate,
    "PROVENANCE": provenance.provenance_gate,
    "CALC": calc.calc_gate,
    "CLOSING": thinking.closing_gate,
    "NO_GOLD_LEAK": thinking.no_gold_leak_gate,
    "MUST_SAY": request.must_say_gate,
    "MUST_NOT_SAY": request.must_not_say_gate,
    "REQ_STYLE": request.req_style_gate,
    "NEAR_DUP": neardup.near_dup_gate,
    reference.NAME: reference.reference_match_gate,
    **{n: thinking.rollout_gate(n) for n in thinking.CORES},
    **think_lane.GATES,
}


ASK_WRITES = (
    "EXTRA_WRITE_ARGS",
    "NO_NOOP",
    "NO_SCHEMA_REJECT_WRITE",
    "PROVENANCE",
    "EXTRA_READS",
)


CONDITIONAL: dict[str, tuple[tuple[str, ...], Callable[[Any, Any, GateCtx], bool]]] = {
    asr.NAME: (BEHAVIOURS, asr.applicable),
    reference.NAME: (("act", "ask"), reference.applicable),
    "CALC": (BEHAVIOURS, calc.applicable),
    "XREF_VISIBLE": (("act", "read_only"), episode.xref_applicable),
    **{name: (("ask",), episode.gold_writes) for name in ASK_WRITES},


    "REVIEW": (BEHAVIOURS, lambda case, rollout, ctx: "REVIEW" in ctx.external),


    "NO_DISTRACTOR_CALL": (BEHAVIOURS, lambda case, rollout, ctx: bool(episode.distractor_apps(case))),
}

TURN_LEVEL = frozenset(
    {*thinking.TURN_GATE_NAMES, "FINISH", "TOOL_KNOWN", "SCHEMA_VALID", "XREF_VISIBLE"}
)


def turn_gates(gates: Any = None) -> tuple[TurnGate, ...]:

    if rc2.enabled(gates):
        return (episode.turn_finish, episode.turn_tool_known, episode.turn_schema_valid,
                episode.turn_xref_visible, rc2.turn_rc2_answer)
    base = (
        episode.turn_finish,
        episode.turn_tool_known,
        episode.turn_schema_valid,
        episode.turn_xref_visible,
        *(thinking.turn_gate(n) for n in thinking.TURN_GATE_NAMES),
    )
    return base + (think_lane.TURN_GATES if thinking.english_frame(gates) else ())


def soft_turn_gates(gates: Any = None) -> tuple[TurnGate, ...]:

    from modules.datagen.checks.episode.turn_support import turn_value_support

    if rc2.enabled(gates):
        return (rc2.turn_rc2_thinking,)
    if gates is None:
        return (turn_value_support,)
    out: tuple[TurnGate, ...] = (
        (turn_value_support,) if getattr(gates, "turn_value_support", None) else ()
    )
    return out + (think_lane.SOFT_TURN_GATES if thinking.english_frame(gates) else ())


def required_for(
    kind: CaseKind, behaviour: Behaviour, *, track: str = "text", gates: Any = None
) -> tuple[str, ...]:

    names = REQUIRED[(kind, behaviour)] + (ASR if track == "asr" else ())
    if rc2.enabled(gates):
        return (*tuple(n for n in names if n not in {*THINK, "PROVENANCE", "CLOSING"}), "RC2_QUALITY")
    return names + (think_lane.REQUIRED if thinking.english_frame(gates) else ())


def conditional_gates(case: Any, rollout: Any, ctx: GateCtx) -> list[str]:

    table = dict(CONDITIONAL)
    if rc2.enabled(getattr(ctx, "cfg", None)):
        table.pop("PROVENANCE", None)
        table.pop("CALC", None)
    elif thinking.english_frame(getattr(ctx, "cfg", None)):
        table.update(think_lane.CONDITIONAL)
    return [
        name
        for name, (behaviours, applies) in table.items()
        if case.gold.behaviour in behaviours and applies(case, rollout, ctx)
    ]


def evaluate(case: Any, rollout: Any, ctx: GateCtx) -> list[GateResult]:

    names = list(
        required_for(
            case.kind,
            case.gold.behaviour,
            track=rollout.track,
            gates=getattr(ctx, "cfg", None),
        )
    )
    try:
        names += [n for n in conditional_gates(case, rollout, ctx) if n not in names]
    except Exception as e:
        return [
            unknown(
                ctx, "CONDITIONAL", f"exception:{type(e).__name__}", conditional_gates
            )
        ]
    results: list[GateResult] = []
    for name in names:
        fn = GATES.get(name)
        if fn is None and name not in ctx.external:
            continue
        try:
            results.append(fn(case, rollout, ctx) if fn else ctx.external[name])
        except Exception as e:
            results.append(
                unknown(ctx, name, f"exception:{type(e).__name__}", fn or evaluate)
            )
    return results


def verdict(
    results: Sequence[GateResult], required: Sequence[str]
) -> tuple[Disposition, RejectKind | None, list[str]]:

    required = tuple(required)
    if not required or len(set(required)) != len(required):
        return "rejected", "unknown", ["GATE_CONTRACT:nonempty_unique_required_gates"]
    try:
        results = tuple(
            GateResult.model_validate(r.model_dump(mode="python")) for r in results
        )
    except (ValueError, TypeError, AttributeError):
        return "rejected", "unknown", ["GATE_CONTRACT:invalid_result"]
    if len({r.name for r in results}) != len(results):
        return "rejected", "unknown", ["GATE_CONTRACT:duplicate_result"]
    fails = [
        f"{r.name}:{c}" for r in results if r.status == "fail" for c in r.reason_codes
    ]
    if fails:
        return "rejected", "fail", fails
    ran = {r.name for r in results}
    reasons = [
        f"{r.name}:{c}"
        for r in results
        if r.status == "unknown"
        for c in r.reason_codes
    ]
    reasons += [f"{n}:not_run" for n in required if n not in ran]
    if reasons:
        return "rejected", "unknown", reasons
    return "accepted", None, []
