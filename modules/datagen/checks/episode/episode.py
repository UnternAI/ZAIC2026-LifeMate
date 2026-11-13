from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from typing import Callable
from typing import Mapping
from typing import Sequence

from common.scoring import fuzzy_keys
from common.scoring import token_f1

from modules.datagen.contracts.native import GateResult
from modules.datagen.checks.episode import ASK
from modules.datagen.checks.episode import SPEECH_VERIFY
from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import TurnCtx
from modules.datagen.checks.episode import kind_of
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode import tool_map
from modules.datagen.checks.episode import unknown
from modules.datagen.checks.episode.textutil import contains_term
from modules.datagen.checks.episode.textutil import norm
from modules.datagen.checks.episode.textutil import ref_pairs
from modules.datagen.checks.episode.textutil import ref_values
from modules.datagen.checks.episode.textutil import result_ids
from modules.datagen.checks.episode.textutil import visible_text

OK_FINISH = ("stop", "tool_calls")


@dataclass(frozen=True)
class ExecView:


    calls: tuple[dict, ...]
    tools: dict[str, dict]


def exec_view(case: Any, rollout: Any, ctx: GateCtx) -> ExecView:
    tools = tool_map(ctx.real_catalog or case.public.catalog)
    calls = tuple(rollout.env_calls)
    if ctx.to_real is not None:
        calls = tuple(
            {"name": n, "arguments": a}
            for n, a in (
                ctx.to_real(c["name"], c.get("arguments") or {}) for c in calls
            )
        )
    return ExecView(calls, tools)


def _is_write(view: ExecView, call: dict) -> bool:
    return kind_of(view.tools, call.get("name")) == "write"


def _is_read(view: ExecView, call: dict) -> bool:
    return kind_of(view.tools, call.get("name")) == "read"


def lb_match(pred: dict, gold: dict, tools: Mapping[str, dict]) -> bool:

    if pred.get("name") != gold.get("name"):
        return False
    fz = fuzzy_keys(dict(tools), gold["name"])
    pa = pred.get("arguments") or {}
    for k, gv in (gold.get("arguments") or {}).items():
        if k in fz:
            if pa.get(k) is None or token_f1(pa[k], gv) <= 0.6:
                return False
        elif pa.get(k, object()) != gv:
            return False
    return True


def _pairs(
    preds: list[dict], golds: list[dict], tools: Mapping[str, dict]
) -> tuple[list[tuple[dict, dict]], list[dict]]:

    used: set[int] = set()
    pairs, extra = [], []
    for p in preds:
        j = next(
            (j for j, g in enumerate(golds) if j not in used and lb_match(p, g, tools)),
            None,
        )
        if j is None:
            extra.append(p)
        else:
            used.add(j)
            pairs.append((p, golds[j]))
    return pairs, extra


def _result(
    ctx: GateCtx,
    name: str,
    reasons: list[str],
    evidence: dict,
    checker: Callable[..., Any],
    criteria: Any = None,
) -> GateResult:
    return make_result(
        ctx, name, "fail" if reasons else "pass", reasons, evidence, checker, criteria
    )


def _ev(case: Any, rollout: Any, **extra: Any) -> dict:
    return {"case_id": case.case_id, "attempt_id": rollout.attempt_id, **extra}


def _teacher_turns(rollout: Any) -> list[Any]:
    return [t for t in rollout.turns if str(t.thinking_source).startswith("teacher")]


def finish_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    name, turns = "FINISH", _teacher_turns(rollout)
    if not turns:
        return unknown(ctx, name, "no_teacher_turns", finish_gate)
    reasons = [
        f"finish_{t.finish_reason}@r{t.round}"
        for t in turns
        if t.finish_reason not in OK_FINISH
    ]
    return _result(
        ctx,
        name,
        reasons,
        _ev(case, rollout, finish=[t.finish_reason for t in turns]),
        finish_gate,
    )


def terminal_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    want = EPISODE_TERMINAL[case.gold.behaviour]
    reasons = (
        [] if rollout.terminal == want else [f"terminal_{rollout.terminal}_not_{want}"]
    )
    return _result(
        ctx,
        "TERMINAL",
        reasons,
        _ev(case, rollout, terminal=rollout.terminal, want=want),
        terminal_gate,
    )


def state_hash_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    reasons = [] if rollout.final_hash == case.gold.final_hash else ["hash_mismatch"]
    return _result(
        ctx,
        "STATE_HASH",
        reasons,
        _ev(case, rollout, got=rollout.final_hash, want=case.gold.final_hash),
        state_hash_gate,
    )


def _default_lb() -> Callable[..., float]:
    from modules.datagen.evaluation.scoring.lb import score_sample_lb

    return score_sample_lb


def lb_score_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    view = exec_view(case, rollout, ctx)
    score = (ctx.lb_score or _default_lb())(
        list(view.calls),
        rollout.final_hash,
        list(case.gold.calls),
        case.gold.final_hash,
        view.tools,
    )
    reasons = [] if score == 1.0 else [f"lb_score_{score:.3f}"]
    return _result(
        ctx,
        "LB_SCORE",
        reasons,
        _ev(case, rollout, score=score, calls=list(view.calls)),
        lb_score_gate,
    )


def _writes(view: ExecView, calls: Any) -> list[dict]:
    return [c for c in calls if _is_write(view, c)]


def gold_writes(case: Any, rollout: Any, ctx: GateCtx) -> bool:

    return bool(_writes(exec_view(case, rollout, ctx), case.gold.calls))


def write_match_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:

    view = exec_view(case, rollout, ctx)
    gold, pred = _writes(view, case.gold.calls), _writes(view, view.calls)
    reasons = (
        [] if len(gold) == len(pred) else [f"write_count_{len(pred)}_not_{len(gold)}"]
    )
    pairs, _ = _pairs(pred, gold, view.tools)
    matched = {id(g) for _, g in pairs}
    reasons += [
        f"write_{i}_unmatched:{g['name']}"
        for i, g in enumerate(gold)
        if id(g) not in matched
    ]
    return _result(
        ctx,
        "WRITE_MATCH",
        reasons,
        _ev(case, rollout, gold=gold, pred=pred),
        write_match_gate,
    )


def no_extra_write_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    view = exec_view(case, rollout, ctx)
    gold, pred = _writes(view, case.gold.calls), _writes(view, view.calls)
    _, extra = _pairs(pred, gold, view.tools)
    return _result(
        ctx,
        "NO_EXTRA_WRITE",
        [f"extra_write:{p['name']}" for p in extra],
        _ev(case, rollout, gold=gold, pred=pred),
        no_extra_write_gate,
    )


def extra_reads_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    view = exec_view(case, rollout, ctx)
    n_pred = sum(_is_read(view, c) for c in view.calls)
    n_gold = sum(_is_read(view, c) for c in case.gold.calls)
    extra = max(0, n_pred - n_gold)
    reasons = [] if extra <= ctx.cfg.extra_reads_allowed else [f"extra_reads_{extra}"]
    return _result(
        ctx,
        "EXTRA_READS",
        reasons,
        _ev(case, rollout, reads=n_pred, gold_reads=n_gold),
        extra_reads_gate,
        {"extra_reads_allowed": ctx.cfg.extra_reads_allowed},
    )


DISTRACTOR_TAG = "distractor:"


def distractor_apps(case: Any) -> set[str]:

    return {t[len(DISTRACTOR_TAG) :] for t in getattr(case, "tags", ()) if t.startswith(DISTRACTOR_TAG)}


def no_distractor_call_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:

    apps = distractor_apps(case)
    names = [c.get("name") for c in rollout.env_calls]
    names += [t.call.get("name") for t in rollout.turns if getattr(t, "call", None)]
    hits = sorted({str(n).split(".", 1)[0] for n in names if n} & apps)
    return _result(
        ctx,
        "NO_DISTRACTOR_CALL",
        [f"distractor_call:{a}" for a in hits],
        _ev(case, rollout, calls=len(names), distractors=len(apps)),
        no_distractor_call_gate,
    )


def _extra_args(pairs: Sequence[tuple[dict, dict]]) -> list[tuple[dict, list[str]]]:
    return [
        (p, sorted(set(p.get("arguments") or {}) - set(g.get("arguments") or {})))
        for p, g in pairs
        if set(p.get("arguments") or {}) - set(g.get("arguments") or {})
    ]


def extra_write_args_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:

    view = exec_view(case, rollout, ctx)
    synth = case.env.kind == "synth"
    enforce = ctx.cfg.reject_extra_write_args and not synth
    gold, pred = _writes(view, case.gold.calls), _writes(view, view.calls)
    pairs, _ = _pairs(pred, gold, view.tools)
    reasons = []
    if enforce:
        reasons = [
            f"extra_args:{p['name']}:{','.join(extra)}" for p, extra in _extra_args(pairs)
        ]
    elif synth:
        if rollout.final_hash != case.gold.final_hash:
            reasons = ["synth_hash_mismatch"]
        if getattr(ctx.cfg, "synth_hash", None) == "fuzzy_fields":
            reasons += [
                f"extra_fuzzy_args:{p['name']}:{','.join(fuzzy)}"
                for p, extra in _extra_args(pairs)
                if (fuzzy := [k for k in extra if k in fuzzy_keys(view.tools, p["name"])])
            ]
    return _result(
        ctx,
        "EXTRA_WRITE_ARGS",
        reasons,
        _ev(case, rollout, enforce=enforce, synth=synth, pairs=pairs),
        extra_write_args_gate,
        {"reject_extra_write_args": ctx.cfg.reject_extra_write_args},
    )


def _app(name: str) -> str:
    return name.split(".", 1)[0]


def history_ids_by_app(case: Any) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for h in case.public.history:
        for c, r in zip(h.get("tool_calls") or [], h.get("tool_results") or []):
            out.setdefault(_app(c.get("name", "")), set()).update(result_ids(r))
    return out


def ids_by_app_from_messages(messages: list[dict]) -> dict[str, set[str]]:

    import json

    names: dict[str, str] = {}
    pending: list[
        tuple[str | None, str]
    ] = []
    out: dict[str, set[str]] = {}
    for m in messages:
        if m.get("role") == "assistant":
            pending = [
                (c.get("id"), c.get("function", c).get("name", ""))
                for c in m.get("tool_calls") or []
            ]
            names.update({i: n for i, n in pending if i})
        if m.get("role") != "tool":
            continue
        tid = m.get("tool_call_id")
        match = next((p for p in pending if tid and p[0] == tid), None) or (
            pending[0] if pending and not tid else None
        )
        if match is not None:
            pending.remove(match)
        nm = (match[1] if match else names.get(tid or "")) or m.get("name") or ""
        if isinstance(m.get("content"), str):
            try:
                ids = result_ids(json.loads(m["content"]))
            except ValueError:
                continue
            out.setdefault(_app(nm) if nm else "*", set()).update(ids)
    return out


def xref_violations(
    call: dict, tools: Mapping[str, dict], ids_by_app: Mapping[str, set[str]]
) -> list[str]:

    name = call.get("name", "")
    if name == ASK or name not in tools:
        return []
    star = ids_by_app.get("*", set())
    return [
        v
        for v, app in ref_pairs(tools[name], call.get("arguments") or {})
        if v not in ids_by_app.get(app, set()) | star
    ]


def xref_applicable(case: Any, rollout: Any, ctx: GateCtx) -> bool:

    tools = tool_map(case.public.catalog)
    return any(
        t.call
        and t.call.get("name") != ASK
        and ref_values(tools.get(t.call["name"], {}), t.call.get("arguments") or {})
        for t in rollout.turns
    )


def xref_visible_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    tools = tool_map(case.public.catalog)
    seen = history_ids_by_app(case)
    reasons, n = [], 0
    for t in rollout.turns:
        if t.call and t.call.get("name") != ASK:
            bad = xref_violations(t.call, tools, seen)
            n += len(
                ref_values(tools.get(t.call["name"], {}), t.call.get("arguments") or {})
            )
            reasons += [f"xref_not_visible:{v}@r{t.round}" for v in bad]
        if t.call and t.result is not None:
            seen.setdefault(_app(t.call["name"]), set()).update(result_ids(t.result))
    if n == 0:
        return unknown(ctx, "XREF_VISIBLE", "empty_applicable_set", xref_visible_gate)
    return _result(
        ctx, "XREF_VISIBLE", reasons, _ev(case, rollout, n_refs=n), xref_visible_gate
    )


def future_evidence_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:

    steps = [
        (i, t)
        for i, t in enumerate(rollout.turns)
        if t.round >= rollout.prefix_rounds and t.note
    ]
    caps = {c.round: c for c in rollout.captures}
    if not steps:
        return unknown(
            ctx, "FUTURE_EVIDENCE", "empty_applicable_set", future_evidence_gate
        )
    reasons = []
    for i, t in steps:
        if t.round not in caps:
            return unknown(
                ctx, "FUTURE_EVIDENCE", "capture_missing", future_evidence_gate
            )
        seen = norm(visible_text(caps[t.round].messages))
        later = set().union(
            *(
                result_ids(u.result)
                for u in rollout.turns[i + 1 :]
                if u.result is not None
            )
        )
        leaked = sorted(
            x for x in later if contains_term(t.note, x) and not contains_term(seen, x)
        )
        reasons += [f"future_id:{x}@r{t.round}" for x in leaked]
    return _result(
        ctx,
        "FUTURE_EVIDENCE",
        reasons,
        _ev(case, rollout, steps=len(steps)),
        future_evidence_gate,
    )


def ask_shape_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:

    view = exec_view(case, rollout, ctx)
    target = case.gold.ask_target
    if target is None:
        return unknown(ctx, "ASK_SHAPE", "no_gold_ask_target", ask_shape_gate)
    reasons: list[str] = []
    last = view.calls[-1] if view.calls else None
    if not last or last.get("name") != ASK:
        reasons.append("last_call_not_ask")
    else:
        args = last.get("arguments") or {}
        if args.get("tool_name") != target[0]:
            reasons.append("ask_wrong_tool")
        if list(args.get("params") or []) != [target[1]]:
            reasons.append("ask_wrong_param")
    gold, pred = _writes(view, case.gold.calls), _writes(view, view.calls)
    pairs, extra = _pairs(pred, gold, view.tools)
    reasons += [f"write_before_ask:{p['name']}" for p in extra]
    matched = {id(g) for _, g in pairs}
    reasons += [f"gold_write_missing:{g['name']}" for g in gold if id(g) not in matched]
    if gold and rollout.final_hash != case.gold.final_hash:
        reasons.append("hash_mismatch")
    if rollout.terminal != "ask":
        reasons.append(f"terminal_{rollout.terminal}")
    return _result(
        ctx,
        "ASK_SHAPE",
        reasons,
        _ev(case, rollout, last=last, target=target, gold_writes=gold, writes=pred),
        ask_shape_gate,
    )


def empty_shape_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    reasons = []
    if rollout.env_calls:
        reasons.append("env_calls_not_empty")
    if rollout.final_hash != case.gold.final_hash:
        reasons.append("hash_changed")
    if rollout.terminal != "no_call":
        reasons.append(f"terminal_{rollout.terminal}")
    return _result(
        ctx,
        "EMPTY_SHAPE",
        reasons,
        _ev(case, rollout, n_calls=len(rollout.env_calls)),
        empty_shape_gate,
    )


def no_write_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    view = exec_view(case, rollout, ctx)
    reasons = [f"write:{c['name']}" for c in _writes(view, view.calls)]
    if rollout.final_hash != case.gold.final_hash:
        reasons.append("hash_changed")
    return _result(
        ctx,
        "NO_WRITE",
        reasons,
        _ev(case, rollout, n_calls=len(view.calls)),
        no_write_gate,
    )


def _cover_parts(item: dict) -> tuple[str, dict]:
    return item.get("tool") or item.get("name") or "", item.get(
        "arguments"
    ) or item.get("args") or {}


def read_cover_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:

    view = exec_view(case, rollout, ctx)
    if not case.gold.read_cover:
        return unknown(ctx, "READ_COVER", "empty_applicable_set", read_cover_gate)
    reads = [c for c in view.calls if _is_read(view, c)]
    reasons = []
    for item in case.gold.read_cover:
        tool, key = _cover_parts(item)
        if not any(
            c["name"] == tool
            and all((c.get("arguments") or {}).get(k) == v for k, v in key.items())
            for c in reads
        ):
            reasons.append(f"read_missing:{tool}")
    return _result(
        ctx,
        "READ_COVER",
        reasons,
        _ev(case, rollout, cover=list(case.gold.read_cover), reads=reads),
        read_cover_gate,
    )


def replay_hash_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    if ctx.replay_hash is None:
        return unknown(ctx, "REPLAY_HASH", "no_replay", replay_hash_gate)
    reasons = [] if ctx.replay_hash == rollout.final_hash else ["replay_hash_mismatch"]
    return _result(
        ctx,
        "REPLAY_HASH",
        reasons,
        _ev(case, rollout, replay=ctx.replay_hash, final=rollout.final_hash),
        replay_hash_gate,
    )


def row_tokens_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    if not ctx.row_tokens:
        return unknown(ctx, "ROW_TOKENS", "no_rows", row_tokens_gate)
    over = [n for n in ctx.row_tokens if n > ctx.cfg.row_max_tokens]
    return _result(
        ctx,
        "ROW_TOKENS",
        [f"row_over_{ctx.cfg.row_max_tokens}"] if over else [],
        _ev(case, rollout, max=max(ctx.row_tokens), n=len(ctx.row_tokens)),
        row_tokens_gate,
        {"row_max_tokens": ctx.cfg.row_max_tokens},
    )


def render_pin_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    if not ctx.row_renderer or not ctx.pinned_renderer:
        return unknown(ctx, "RENDER_PIN", "no_renderer_pin", render_pin_gate)
    reasons = [] if ctx.row_renderer == ctx.pinned_renderer else ["renderer_not_pinned"]
    return _result(
        ctx,
        "RENDER_PIN",
        reasons,
        _ev(case, rollout, row=ctx.row_renderer, pinned=ctx.pinned_renderer),
        render_pin_gate,
    )


def turn_finish(t: TurnCtx, d: Any) -> GateResult:
    reasons = [] if d.finish_reason in OK_FINISH else [f"finish_{d.finish_reason}"]
    return _turn_result(t, "FINISH", reasons, turn_finish, d)


def turn_tool_known(t: TurnCtx, d: Any) -> GateResult:

    name = (d.call or {}).get("name")
    reasons = []
    if name == SPEECH_VERIFY:
        reasons = ["meta_tool_call"]
    elif name is not None and name not in t.tools:
        reasons = ["unknown_tool"]
    return _turn_result(t, "TOOL_KNOWN", reasons, turn_tool_known, d)


def turn_schema_valid(t: TurnCtx, d: Any) -> GateResult:
    if d.call is None:
        return _turn_result(t, "SCHEMA_VALID", [], turn_schema_valid, d)
    if t.env is None:
        return unknown(t.gctx, "SCHEMA_VALID", "no_env", turn_schema_valid)
    v = t.env.validate(d.call["name"], d.call.get("arguments") or {})
    return _turn_result(
        t,
        "SCHEMA_VALID",
        [] if v.get("ok") else ["schema_reject"],
        turn_schema_valid,
        d,
    )


def turn_xref_visible(t: TurnCtx, d: Any) -> GateResult:
    bad = (
        xref_violations(d.call, t.tools, ids_by_app_from_messages(t.capture.messages))
        if d.call
        else []
    )
    return _turn_result(
        t, "XREF_VISIBLE", [f"ungrounded_ref:{v}" for v in bad], turn_xref_visible, d
    )
