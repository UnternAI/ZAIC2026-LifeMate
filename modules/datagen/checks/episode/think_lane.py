from __future__ import annotations

import hashlib
from dataclasses import dataclass
from dataclasses import fields
from functools import lru_cache
from typing import Any
from typing import Mapping

import modules.datagen.checks.thinking.fidelity as F
import modules.datagen.checks.thinking.grounding as G
import modules.datagen.checks.thinking.hint_leak as HL
import modules.datagen.checks.thinking.meta as M
import modules.datagen.checks.thinking.step as S
import modules.datagen.checks.thinking.temporal as T
from modules.datagen.checks.episode import ASK
from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import TurnCtx
from modules.datagen.checks.episode import kind_of
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode import tool_map
from modules.datagen.checks.episode import trained_turns
from modules.datagen.checks.episode import unknown
from modules.datagen.checks.episode.textutil import visible_text
from modules.datagen.checks.episode.thinking import ENGLISH_FRAME
from modules.datagen.checks.episode.thinking import catalog_text
from modules.datagen.checks.episode.thinking import english_frame
from modules.datagen.contracts.native import GateResult

THINK_STYLE = "THINK_STYLE"
FREETEXT_WRITTEN = "FREETEXT_WRITTEN"
TEMPORAL_DERIVATION = "TEMPORAL_DERIVATION"
STOP_GROUNDING = "STOP_GROUNDING"


FALLBACK_PROMPTS = ("teacher_solver_en", "teacher_solver", "solver_format_hint", "solver_format_hint_en")
NOT_APPLICABLE = "not_applicable"


@lru_cache(maxsize=1)
def fallback_hints() -> tuple[str, ...]:
    from modules.datagen.agents.native import load_prompt

    return tuple(load_prompt(name) for name in FALLBACK_PROMPTS)


def solver_hints(ctx: Any) -> tuple[str, ...]:

    given = tuple(h for h in (getattr(ctx, "solver_hints", None) or ()) if h)
    return given or fallback_hints()


def gate_inputs(cfg: Any, solver_text: str, *more: str) -> dict[str, Any]:

    routed_rc2 = getattr(cfg.gates, "teacher_policy", None) == "rc2"
    if (not english_frame(cfg.gates) and not routed_rc2) or "solver_hints" not in {
        f.name for f in fields(GateCtx)
    }:
        return {}
    return {"solver_hints": (solver_text, *(m for m in more if m))}


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class NoteStep:


    round: int
    note: str
    call: dict | None
    messages: tuple[dict, ...]
    visible: str
    catalog: str

    @property
    def seen(self) -> str:

        return self.visible + "\n" + self.catalog


def note_step(
    capture: Any, note: str | None, call: dict | None, tools: Mapping[str, dict]
) -> NoteStep:
    messages = tuple(capture.messages)
    return NoteStep(
        capture.round,
        note or "",
        call,
        messages,
        visible_text(list(messages)),
        catalog_text(tools),
    )


def _steps(rollout: Any, tools: Mapping[str, dict]) -> list[NoteStep]:
    caps = {c.round: c for c in rollout.captures}
    return [
        note_step(caps[t.round], t.note, t.call, tools)
        for t in trained_turns(rollout)
        if t.round in caps
    ]


def style_issues(s: NoteStep, hints: tuple[str, ...]) -> tuple[list[str], list[str]]:

    note = s.note
    if not note.strip():
        return [], []
    reasons: list[str] = []
    if M.check_meta(note, M.user_text_of(list(s.messages))).status.value == "fail":
        reasons.append("meta_leak")
    leak = HL.check_hint_leak(note, s.seen, hints=hints)
    if leak.status.value == "fail":
        reasons.append("hint_leak")
    if S._talk(S.INSTRUCTION_TALK_RE, note, s.visible):
        reasons.append("instruction_talk")
    if S._talk(S.RULE_CITATION_RE, note, s.visible):
        reasons.append("rule_citation")
    return reasons, [" ".join(g) for g in leak.shared[:5]]


def fuzzy_view(spec: Mapping, arguments: Mapping) -> tuple[dict, dict]:

    props = (spec.get("parameters") or {}).get("properties") or {}
    fuzzy = {k: p for k, p in props.items() if (p or {}).get("x-match") == "fuzzy"}
    return {"parameters": {"properties": fuzzy}}, {
        k: v for k, v in (arguments or {}).items() if k in fuzzy
    }


def _free_texts(spec: dict, args: dict) -> list[str]:

    out = []
    for name, value in args.items():
        kind = F.arg_kind(spec, name, value)
        values = value if kind == "text_list" else [value] if kind == "text" else []
        if any(str(v).strip() for v in values):
            out.append(name)
    return out


def freetext_issues(s: NoteStep, tools: Mapping[str, dict]) -> list[str] | None:

    call = s.call
    if not call or kind_of(tools, call.get("name")) != "write":
        return None
    spec, args = fuzzy_view(tools.get(call["name"]) or {}, call.get("arguments") or {})
    if not _free_texts(spec, args):
        return None
    return [
        f"freetext_unquoted:{name}"
        for name in dict.fromkeys(F.unquoted_free_text(spec, s.note, args))
    ]


def temporal_issues(s: NoteStep) -> tuple[list[str], str] | None:

    if s.call is None:
        return None
    t = T.check_teacher_response(s.visible, s.note, [s.call])
    if not t.applicable:
        return None
    if t.status.value == "pass":
        return [], t.observed
    reasons = ["temporal_fail"]
    if S.IR_TALK_RE.search(s.note):
        reasons.append("ir_notation_talk")
    return reasons, t.observed


def current_turn(messages: tuple[dict, ...]) -> tuple[str, list[str]]:

    last = max((i for i, m in enumerate(messages) if m.get("role") == "user"), default=-1)
    user = str(messages[last].get("content") or "") if last >= 0 else ""
    results = [
        str(m.get("content") or "")
        for m in messages[last + 1 :]
        if m.get("role") == "tool"
    ]
    return user, results


def grounding_issues(s: NoteStep) -> tuple[list[str], str] | None:

    user, results = current_turn(s.messages)
    if not results:
        return None
    g = G.check_grounding(s.note, user, results)
    if not g.applicable:
        return None
    return ([] if g.status.value == "pass" else ["stale_thinking"]), g.observed


def closing_step(rollout: Any, tools: Mapping[str, dict]) -> NoteStep | None:

    steps = _steps(rollout, tools)
    if not steps:
        return None
    last = steps[-1]
    if (rollout.terminal in ("stop", "no_call") and last.call is None) or (
        rollout.terminal == "ask" and (last.call or {}).get("name") == ASK
    ):
        return last
    return None


def _turn_evidence(t: TurnCtx, d: Any, **extra: Any) -> dict:
    return {
        "round": t.capture.round,
        "prompt_sha1": t.capture.prompt_sha1,
        "note": d.note,
        **extra,
    }


def _style_criteria(hints: tuple[str, ...]) -> dict:
    return {"language_policy": ENGLISH_FRAME, "hints_sha256": [_sha(h) for h in hints]}


def turn_think_style(t: TurnCtx, d: Any) -> GateResult:
    s = note_step(t.capture, d.note, d.call, t.tools)
    hints = solver_hints(t.gctx)
    reasons, shared = style_issues(s, hints)
    return make_result(
        t.gctx,
        THINK_STYLE,
        "fail" if reasons else "pass",
        reasons,
        _turn_evidence(t, d, hint_ngrams=shared),
        style_issues,
        _style_criteria(hints),
    )


def turn_freetext_written(t: TurnCtx, d: Any) -> GateResult:
    reasons = freetext_issues(note_step(t.capture, d.note, d.call, t.tools), t.tools)
    return make_result(
        t.gctx,
        FREETEXT_WRITTEN,
        "fail" if reasons else "pass",
        reasons if reasons is not None else [NOT_APPLICABLE],
        _turn_evidence(t, d, call=d.call),
        freetext_issues,
    )


def turn_temporal_derivation(t: TurnCtx, d: Any) -> GateResult:

    out = temporal_issues(note_step(t.capture, d.note, d.call, t.tools))
    reasons, observed = out if out is not None else ([NOT_APPLICABLE], None)
    failed = out is not None and bool(out[0])
    return make_result(
        t.gctx,
        TEMPORAL_DERIVATION,
        "fail" if failed else "pass",
        reasons,
        _turn_evidence(t, d, call=d.call, observed=observed),
        temporal_issues,
    )


TURN_GATES = (turn_think_style, turn_freetext_written)
SOFT_TURN_GATES = (turn_temporal_derivation,)


def _rollout_evidence(case: Any, rollout: Any, steps: list[dict]) -> dict:
    return {"case_id": case.case_id, "attempt_id": rollout.attempt_id, "steps": steps}


def think_style_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    steps = [s for s in _steps(rollout, tool_map(case.public.catalog)) if s.note.strip()]
    if not steps:
        return unknown(ctx, THINK_STYLE, "empty_applicable_set", style_issues)
    hints = solver_hints(ctx)
    reasons, rows = [], []
    for s in steps:
        codes, shared = style_issues(s, hints)
        reasons += [f"{c}@r{s.round}" for c in codes]
        rows.append({"round": s.round, "note": s.note, "hint_ngrams": shared})
    return make_result(
        ctx,
        THINK_STYLE,
        "fail" if reasons else "pass",
        reasons,
        _rollout_evidence(case, rollout, rows),
        style_issues,
        _style_criteria(hints),
    )


def _freetext_steps(case: Any, rollout: Any) -> list[tuple[NoteStep, list[str]]]:
    tools = tool_map(case.public.catalog)
    return [
        (s, r)
        for s in _steps(rollout, tools)
        if (r := freetext_issues(s, tools)) is not None
    ]


def freetext_applicable(case: Any, rollout: Any, ctx: GateCtx) -> bool:

    return bool(_freetext_steps(case, rollout))


def freetext_written_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    judged = _freetext_steps(case, rollout)
    if not judged:
        return unknown(ctx, FREETEXT_WRITTEN, "empty_applicable_set", freetext_issues)
    reasons = [f"{c}@r{s.round}" for s, codes in judged for c in codes]
    rows = [{"round": s.round, "note": s.note, "call": s.call} for s, _ in judged]
    return make_result(
        ctx,
        FREETEXT_WRITTEN,
        "fail" if reasons else "pass",
        reasons,
        _rollout_evidence(case, rollout, rows),
        freetext_issues,
    )


def _temporal_steps(case: Any, rollout: Any) -> list[tuple[NoteStep, list[str], str]]:
    tools = tool_map(case.public.catalog)
    return [
        (s, *r) for s in _steps(rollout, tools) if (r := temporal_issues(s)) is not None
    ]


def temporal_applicable(case: Any, rollout: Any, ctx: GateCtx) -> bool:

    return bool(_temporal_steps(case, rollout))


def temporal_derivation_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    judged = _temporal_steps(case, rollout)
    if not judged:
        return unknown(ctx, TEMPORAL_DERIVATION, "empty_applicable_set", temporal_issues)
    reasons = [f"{c}@r{s.round}" for s, codes, _ in judged for c in codes]
    rows = [
        {"round": s.round, "note": s.note, "call": s.call, "observed": obs}
        for s, _, obs in judged
    ]
    return make_result(
        ctx,
        TEMPORAL_DERIVATION,
        "fail" if reasons else "pass",
        reasons,
        _rollout_evidence(case, rollout, rows),
        temporal_issues,
    )


def _grounding(case: Any, rollout: Any) -> tuple[NoteStep, list[str], str] | None:
    s = closing_step(rollout, tool_map(case.public.catalog))
    r = grounding_issues(s) if s is not None else None
    return (s, *r) if r is not None else None


def grounding_applicable(case: Any, rollout: Any, ctx: GateCtx) -> bool:

    return _grounding(case, rollout) is not None


def stop_grounding_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    judged = _grounding(case, rollout)
    if judged is None:
        return unknown(ctx, STOP_GROUNDING, "empty_applicable_set", grounding_issues)
    s, codes, observed = judged
    return make_result(
        ctx,
        STOP_GROUNDING,
        "fail" if codes else "pass",
        [f"{c}@r{s.round}" for c in codes],
        _rollout_evidence(
            case, rollout, [{"round": s.round, "note": s.note, "observed": observed}]
        ),
        grounding_issues,
    )


GATES = {
    THINK_STYLE: think_style_gate,
    FREETEXT_WRITTEN: freetext_written_gate,
    TEMPORAL_DERIVATION: temporal_derivation_gate,
    STOP_GROUNDING: stop_grounding_gate,
}
REQUIRED = (THINK_STYLE,)

CONDITIONAL = {
    FREETEXT_WRITTEN: (("act", "ask"), freetext_applicable),
    TEMPORAL_DERIVATION: (("act", "read_only", "ask", "empty"), temporal_applicable),
    STOP_GROUNDING: (("read_only", "ask", "empty"), grounding_applicable),
}
