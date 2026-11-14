from __future__ import annotations

from pathlib import Path
from typing import Literal

from modules.datagen.contracts.native import (
    ArtifactRef,
    Contract,
    GateResult,
    canonical_hash,
)


class C3Admission(Contract):
    case_id: str
    attempt_id: str
    admission: Literal["strict", "gold_equivalent", "rejected", "unknown"]
    gate: GateResult
    teacher_extra_optional_args: tuple[str, ...] = ()
    teacher_text_differs: tuple[str, ...] = ()
    solver_thinking_allowed: bool = False
    api_audit_required: bool = True


def compare_attempt(
    case,
    rollout,
    rmap,
    catalog,
    *,
    strict_accepted=False,
    evidence_refs: tuple[ArtifactRef, ...] = (),
) -> C3Admission:

    from modules.datagen.sft.episodes.renamed import one_sided

    failures, unknowns, extras, texts = [], [], [], []
    if not evidence_refs:
        unknowns.append("missing_attempt_evidence")
    if not one_sided(case):
        failures.append("not_one_sided_c3")
    if rollout.get("case_id") != case.case_id:
        failures.append("attempt_case_mismatch")
    if rollout.get("role") != "solver" or rollout.get("prefix_rounds", 0):
        failures.append("not_fresh_blind_solver")
    if rollout.get("terminal") not in ("stop", "ask", "no_call"):
        failures.append("unfinished_attempt")
    if not rollout.get("final_hash"):
        unknowns.append("missing_state_hash")
    elif rollout["final_hash"] != case.gold.final_hash:
        failures.append("state_hash_mismatch")
    calls = rollout.get("env_calls")
    if calls is None:
        unknowns.append("missing_executed_calls")
        calls = []
    results = [
        t["result"] for t in rollout.get("turns", ()) if t.get("result") is not None
    ]
    if len(results) != len(calls):
        unknowns.append("missing_call_results")
    if any(isinstance(r, dict) and r.get("ok") is False for r in results):
        failures.append("schema_rejected_call")
    specs = {t["name"]: t for a in catalog["apps"] for t in a["tools"]}
    gold = case.gold.calls
    if len(calls) != len(gold):
        failures.append("call_count_mismatch")
    for i, (actual, expected) in enumerate(zip(calls, gold)):
        try:
            name, args = rmap.to_real_view(
                actual["name"], actual.get("arguments") or {}
            )
        except (KeyError, TypeError, AttributeError):
            failures.append("malformed_call")
            continue
        if name != expected["name"]:
            failures.append("tool_order_mismatch")
            continue
        spec = specs.get(name)
        if spec is None:
            unknowns.append("missing_tool_schema")
            continue
        params = spec["parameters"]
        properties = params.get("properties", {})
        required = set(params.get("required", ()))
        want = expected.get("arguments") or {}
        for key, value in want.items():
            if key not in args:
                failures.append("missing_gold_argument")
            elif canonical_hash(args[key]) != canonical_hash(value):
                prop = properties.get(key)
                if prop is None:
                    unknowns.append("missing_gold_argument_schema")
                elif (
                    prop.get("x-match") == "fuzzy"
                    and isinstance(value, str)
                    and isinstance(args[key], str)
                ):
                    texts.append(f"r{i}:{key}")
                else:
                    failures.append("exact_argument_mismatch")
        for key in args.keys() - want.keys():
            if key not in properties or key in required:
                failures.append("extra_not_optional_argument")
            else:
                extras.append(f"r{i}:{key}")
    status = "fail" if failures else "unknown" if unknowns else "pass"
    reasons = tuple(sorted(set(failures or unknowns))) or (
        "same_tools_exact_fields_and_official_state",
    )
    gate = GateResult(
        name="C3_GOLD_EQUIVALENCE",
        status=status,
        reason_codes=reasons,
        input_hash=canonical_hash(
            {
                "case": case,
                "rollout": rollout,
                "catalog": catalog,
                "rename_map": rmap,
                "strict_accepted": strict_accepted,
            }
        ),
        checker_hash=canonical_hash(Path(__file__).read_bytes()),
        criteria_hash=canonical_hash(
            "c3_gold_equivalent.v1; all calls; required fields; optional extras; fuzzy text; official hash; fresh terminal; evidence"
        ),
        evidence_refs=evidence_refs,
    )
    admission = (
        (
            "strict"
            if strict_accepted and not extras and not texts
            else "gold_equivalent"
        )
        if status == "pass"
        else "rejected"
        if status == "fail"
        else "unknown"
    )
    return C3Admission(
        case_id=case.case_id,
        attempt_id=rollout.get("attempt_id", ""),
        admission=admission,
        gate=gate,
        teacher_extra_optional_args=tuple(extras),
        teacher_text_differs=tuple(texts),
        solver_thinking_allowed=admission == "strict",
    )
