from __future__ import annotations

import re
from typing import Literal

from modules.datagen.contracts.native import Contract
from modules.datagen.sources.authored import tables
from modules.datagen.sources.authored.flows import doc_issues
from modules.datagen.sources.authored.pack import PackIssue, topup_names
from modules.datagen.sources.curriculum.blueprint import (
    FeedbackIssue,
    get_path,
    read_is_empty,
)

FLOWS = frozenset({"NE1", "NE2", "NF1", "NF2", "GR1", "GR0", "PY1", "PY2", "PY3"})


class RecoveryVerdict(Contract):
    status: Literal["pass", "fail", "unknown"]
    reasons: tuple[str, ...]
    evidence: dict


def active(pack, key):
    family, doc = pack.family, pack.flows.get(key)
    if family is None or doc is None or "B8" not in topup_names(family.topup):
        return None
    plan = tables.plan_for(family.table, key, family.wave, family.topup)
    if (
        plan is None
        or doc.flow not in (plan.flow, *plan.alt_flows)
        or doc.flow not in FLOWS
    ):
        return None
    return doc


def refusal_steps(pack, key) -> frozenset[int]:
    doc = active(pack, key)
    return (
        frozenset({REFUSAL_INDEX[doc.flow]})
        if doc and doc.flow in REFUSAL_INDEX
        else frozenset()
    )


def _tools(pack):
    return {f"{a.app_id}.{t.name}": t for a in pack.apps.values() for t in a.tools}


def _issue(code, message):
    return FeedbackIssue(code=f"b8_{code}", message=message)


def blueprint_issues(pack, key, authored):
    if active(pack, key) is None:
        return []
    verdict = check_execution(pack, key, authored[0].answer)
    return (
        [FeedbackIssue.model_validate(x) for x in verdict.evidence.get("issues", [])]
        if verdict.status != "unknown"
        else [_issue("execution_unknown", "Missing executed evidence.")]
    )


def flow_issues(state, key, plan):
    doc = active(state.pack, key)
    if doc is None:
        return []
    out = []
    slot = state.slots.get(key)
    if slot is None or not slot.authored:
        return _pack_issues(
            key,
            [_issue("execution_unknown", "Executed blueprint evidence is required.")],
        )
    out += blueprint_issues(state.pack, key, slot.authored)
    if out:
        return _pack_issues(key, out)
    if key in tables.B8_PAIRS:
        twin_key = tables.B8_PAIRS[key]
        twin = state.pack.flows.get(twin_key)
        twin_slot = state.slots.get(twin_key)
        if twin is None or twin_slot is None or not twin_slot.authored:
            out += [
                _issue(
                    "twin_missing",
                    "Every empty-read cell needs an executed same-world non-empty twin.",
                )
            ]
        else:
            bp, other = doc.blueprint, twin.blueprint
            if (
                len(other.calls) != len(bp.calls) + 1
                or bp.calls[-1].tool != other.calls[-2].tool
                or (
                    [c.model_dump() for c in bp.calls[:-1]]
                    != [c.model_dump() for c in other.calls[:-2]]
                )
                or bp.history != other.history
                or bp.ask.tool != other.calls[-1].tool
            ):
                out += [
                    _issue(
                        "twin_shape",
                        "Twin differs only in the lookup value and the final ask versus write.",
                    )
                ]
            left = bp.calls[-1].args
            right = other.calls[-2].args if len(other.calls) >= 2 else {}
            if (
                len(other.calls) < 2
                or set(left) != set(right)
                or sum(left[n] != right.get(n) for n in left) != 1
            ):
                out += [
                    _issue(
                        "twin_filter",
                        "Twins use the same filter names and differ in exactly one lookup value.",
                    )
                ]
    if key in tables.B8_GUARD_PAIRS:
        twin_key = tables.B8_GUARD_PAIRS[key]
        twin = state.pack.flows.get(twin_key)
        twin_slot = state.slots.get(twin_key)
        if twin is None or twin_slot is None or not twin_slot.authored:
            out += [
                _issue(
                    "stop_twin_missing",
                    "A retry cell requires an executed unfixable no-retry twin.",
                )
            ]
        elif (
            twin.blueprint.calls != doc.blueprint.calls[:2]
            or twin.blueprint.history != doc.blueprint.history
        ):
            out += [
                _issue(
                    "stop_twin_attempt",
                    "The no-retry twin keeps exactly the same read and refused first attempt.",
                )
            ]
    return _pack_issues(key, out)


def scenario_issues(state, key, plan):
    doc = active(state.pack, key)
    if doc is None:
        return []
    sc = state.pack.scenarios[key]
    out = []
    if key in tables.B8_PAIRS:
        twin_key = tables.B8_PAIRS[key]
        twin, other = state.pack.flows.get(twin_key), state.pack.scenarios.get(twin_key)
        if twin is None or other is None:
            return _pack_issues(
                key,
                [_issue("twin_request_missing", "Twin request evidence is required.")],
                "scenarios",
            )
        a = [
            str(r.literal)
            for r in doc.blueprint.calls[-1].args.values()
            if r.literal is not None
        ]
        b = [
            str(r.literal)
            for r in twin.blueprint.calls[-2].args.values()
            if r.literal is not None
        ]

        def form(text, values):
            for value in sorted(values, key=len, reverse=True):
                text = text.replace(value, "<item>")
            return text

        left = [
            form(v.audio_text, a) for req in sc.requests.values() for v in req.variants
        ]
        right = [
            form(v.audio_text, b)
            for req in other.requests.values()
            for v in req.variants
        ]
        if left != right:
            out += [
                _issue(
                    "twin_request_form",
                    "Empty and non-empty twins keep exactly the same request form except the lookup value.",
                )
            ]
    return _pack_issues(key, out, "scenarios")
