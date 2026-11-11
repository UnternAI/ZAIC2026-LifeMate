from __future__ import annotations

from typing import Any

from modules.datagen.contracts.native import GateResult
from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode import unknown


def denylist_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:

    name = "DENYLIST"
    if ctx.deny is None:
        return unknown(ctx, name, "no_denylist", denylist_gate)
    names: list[str] = []
    for app in case.public.catalog.get("apps", []):
        names += [app.get("id", ""), app.get("name_vi", "")] + [
            t.get("name", "") for t in app.get("tools", [])
        ]
    names = [n for n in names if n]
    if not names:
        return unknown(ctx, name, "empty_applicable_set", denylist_gate)
    hits = [
        f"denied:{i}" for i, n in enumerate(names) if ctx.deny.hit(n)
    ]
    return make_result(
        ctx,
        name,
        "fail" if hits else "pass",
        hits,
        {"case_id": case.case_id, "n_names": len(names)},
        denylist_gate,
    )


def _construction(case: Any, ctx: GateCtx, key: str, name: str) -> GateResult:
    if case.author_sha is None:
        return unknown(ctx, name, "no_author_notes", _construction)
    block = (ctx.blobs.get_json(case.author_sha).get("construction") or {}).get(key)
    checks = (block or {}).get("checks") or {}
    if not checks:
        return unknown(ctx, name, "empty_applicable_set", _construction)
    failed = [f"check_failed:{k}" for k, v in sorted(checks.items()) if v is not True]
    return make_result(
        ctx,
        name,
        "fail" if failed else "pass",
        failed,
        {"case_id": case.case_id, "kind": block.get("kind"), "checks": checks},
        _construction,
    )


def construction_ask_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    return _construction(case, ctx, "ask", "CONSTRUCTION_ASK")


def construction_empty_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:
    return _construction(case, ctx, "empty", "CONSTRUCTION_EMPTY")


def critic_agree_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:

    name, v, beh = "CRITIC_AGREE", ctx.critic, case.gold.behaviour
    if v is None:
        return unknown(ctx, name, "critic_missing_or_unparsable", critic_agree_gate)
    if beh not in ("ask", "empty"):
        return unknown(ctx, name, "not_applicable", critic_agree_gate)
    reasons: list[str] = []
    if beh == "empty":
        if v.verdict != "out_of_scope":
            reasons.append(f"critic_{v.verdict}")
    else:
        tool, param = v.tool, v.missing_param
        if (
            ctx.to_real is not None and tool and param
        ):
            tool, mapped = ctx.to_real(tool, {param: None})
            param = next(iter(mapped), param)
        if v.verdict != "needs_ask":
            reasons.append(f"critic_{v.verdict}")
        elif (tool, param) != tuple(case.gold.ask_target or ()):
            reasons.append("critic_other_target")
    return make_result(
        ctx,
        name,
        "fail" if reasons else "pass",
        reasons,
        {
            "case_id": case.case_id,
            "verdict": v.verdict,
            "tool": v.tool,
            "param": v.missing_param,
            "gold": case.gold.ask_target,
        },
        critic_agree_gate,
    )
