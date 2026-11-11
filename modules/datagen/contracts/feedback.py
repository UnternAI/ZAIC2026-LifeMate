from __future__ import annotations
from typing import Annotated
from typing import Literal
from pydantic import Field
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import FeedbackIssue
from modules.datagen.contracts.core import GateResult
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import ToolCall
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.checks.engine import REQUIRED_GATES

GateName = str
OWNERS = {
    "case": "author",
    "solver": "solver",
    "reviewer": "reviewer",
    "renderer": "renderer",
    "transport": "infrastructure",
    "curriculum": "curriculum",
}
SCOPES = {
    "case": ("reference_calls", "initial_world", "expected_terminal"),
    "solver": (),
    "reviewer": ("audit",),
    "renderer": ("recipe",),
    "transport": ("infrastructure",),
    "curriculum": ("next_quota",),
}


class DiagnosisEvidence(Contract):
    criterion: Nonempty
    observed: Nonempty
    expected: Nonempty
    evidence_refs: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]
    origin: Literal["case", "solver", "reviewer", "renderer", "transport", "curriculum"]
    criteria_hash: Digest
    input_hash: Digest


class RepairBudgets(Contract):
    case_version: Annotated[int, Field(ge=1, le=2)]
    attempts_this_version: Annotated[int, Field(ge=0)]
    total_attempts: Annotated[int, Field(ge=0)]
    audit_runs: Annotated[int, Field(ge=0)]
    max_case_versions: Annotated[int, Field(ge=1, le=2)] = 2
    max_attempts_per_version: Literal[1] = 1
    max_solver_attempts: Annotated[int, Field(ge=1, le=40)] = 40
    max_audits: Annotated[int, Field(ge=1, le=2)] = 2


class RepairDecision(Contract):
    action: Literal[
        "repair_case",
        "hard_backlog",
        "reaudit",
        "blocked_infra",
        "new_recipe",
        "reserve",
        "rejected",
        "unsent",
    ]
    owner: Nonempty
    reason: Nonempty
    required_retests: tuple[Nonempty, ...]


class Change(Contract):
    kind: Literal[
        "case", "reference", "reviewer", "renderer", "transport", "curriculum"
    ]
    twin_slots: tuple[Nonempty, ...] = ()


def invalidate(change: Change) -> set[GateName]:
    if change.kind in {"case", "reference"}:
        gates = set(REQUIRED_GATES) | {
            "PREFLIGHT",
            "STUDENT_COMPATIBILITY",
            "LINEAGE_SPLIT",
            "BATCH_QUALITY",
        }
    elif change.kind == "reviewer":
        gates = {
            "ROLE_SPLIT",
            "CASE_SEMANTICS",
            "REASONING_CAUSAL",
            "STUDENT_COMPATIBILITY",
            "BATCH_QUALITY",
        }
    elif change.kind == "renderer":
        gates = {
            "RENDER_AND_TOKENS",
            "ROLE_SPLIT",
            "REASONING_CAUSAL",
            "STUDENT_COMPATIBILITY",
            "BATCH_QUALITY",
        }
    elif change.kind == "transport":
        gates = set(REQUIRED_GATES)
    else:
        gates = {"BATCH_QUALITY"}
    if change.twin_slots:
        gates |= {"PAIR_RELATION", "BATCH_QUALITY"}
    return gates


def diagnose(
    results: list[GateResult], evidence: list[DiagnosisEvidence]
) -> list[FeedbackIssue]:
    if not results or len({r.name for r in results}) != len(results):
        raise ValueError("diagnosis requires a nonempty unique gate vector")
    if len({(r.criteria_hash, r.input_hash, r.checker_hash) for r in results}) != 1:
        raise ValueError("mixed frozen criteria or input bindings")
    by_name = {r.name: r for r in results}
    issues = []
    for item in evidence:
        gate = by_name.get(item.criterion)
        if gate is None or (item.criteria_hash, item.input_hash) != (
            gate.criteria_hash,
            gate.input_hash,
        ):
            raise ValueError("diagnosis evidence differs from evaluated criteria/input")
        if not set(item.evidence_refs).issubset(set(gate.evidence_refs)):
            raise ValueError("diagnosis cites unavailable gate evidence")


        if gate.status == "pass" and item.origin != "curriculum":
            raise ValueError("passing criterion is not a confirmed fault")
        retests = tuple(
            sorted(
                invalidate(
                    Change(
                        kind="reference"
                        if item.origin == "case"
                        else item.origin
                        if item.origin != "solver"
                        else "case"
                    )
                )
            )
        )
        issues.append(
            FeedbackIssue(
                issue_id=canonical_hash(item),
                criterion=item.criterion,
                observed=item.observed,
                expected=item.expected,
                evidence_refs=item.evidence_refs,
                origin=item.origin,
                owner=OWNERS[item.origin],
                confidence=1,
                allowed_changes=SCOPES[item.origin],
                invariants=(
                    "frozen_intent",
                    "frozen_criteria",
                    "preserve_solver_bytes",
                ),
                required_retests=retests,
                criteria_hash=item.criteria_hash,
                before_gates=tuple(results),
            )
        )
    return issues


def _validate_issue(issue):
    issue = FeedbackIssue.model_validate(issue.model_dump(mode="python"))
    if (
        issue.owner != OWNERS[issue.origin]
        or issue.allowed_changes != SCOPES[issue.origin]
    ):
        raise ValueError("owner or scope cannot override cause policy")
    gate_kind = (
        "reference"
        if issue.origin == "case"
        else "case"
        if issue.origin == "solver"
        else issue.origin
    )
    if not invalidate(Change(kind=gate_kind)).issubset(issue.required_retests):
        raise ValueError("required retests cannot be reduced")
    if (
        not issue.before_gates
        or len({r.name for r in issue.before_gates}) != len(issue.before_gates)
        or any(r.criteria_hash != issue.criteria_hash for r in issue.before_gates)
        or len({(r.input_hash, r.checker_hash) for r in issue.before_gates}) != 1
    ):
        raise ValueError(
            "issue must bind complete fixed criteria and prior gate evidence"
        )
    target = [r for r in issue.before_gates if r.name == issue.criterion]
    if (
        len(target) != 1
        or not set(issue.evidence_refs).issubset(target[0].evidence_refs)
        or target[0].status == "pass"
        and issue.origin != "curriculum"
    ):
        raise ValueError("issue must bind its observed criterion and evidence")
    return issue


def route(issue: FeedbackIssue, budgets: RepairBudgets) -> RepairDecision:
    issue = _validate_issue(issue)
    budgets = RepairBudgets.model_validate(budgets.model_dump(mode="python"))
    if (
        issue.owner != OWNERS[issue.origin]
        or issue.allowed_changes != SCOPES[issue.origin]
    ):
        raise ValueError("owner or scope cannot override cause policy")
    action = {
        "case": "repair_case",
        "solver": "hard_backlog",
        "reviewer": "reaudit",
        "transport": "blocked_infra",
        "renderer": "new_recipe",
        "curriculum": "reserve",
    }[issue.origin]
    reason = "fixed cause-owner policy"
    if action == "repair_case":
        if budgets.case_version >= budgets.max_case_versions:
            action, reason = "rejected", "case version budget exhausted"
        elif budgets.total_attempts >= budgets.max_solver_attempts:
            action, reason = "unsent", "shared solver attempt budget exhausted"
    if action == "reaudit" and budgets.audit_runs >= budgets.max_audits:
        action, reason = "blocked_infra", "whole audit run budget exhausted"
    return RepairDecision(
        action=action,
        owner=issue.owner,
        reason=reason,
        required_retests=issue.required_retests,
    )


def catalog_schema_hash(catalog) -> str:


    tools = []
    for entry in catalog:
        for tool in entry.get("tools", [entry]):
            tools.append({k: tool.get(k) for k in ("name", "kind", "parameters")})
    return canonical_hash(tools)


def twin_invariant_hash(case: CaseVersion) -> str:
    return canonical_hash(
        {
            "intent": case.intent.model_dump(mode="json"),
            "family_id": case.family_id,
            "lineage_component_id": case.lineage_component_id,
            "history": case.history,
            "source_ids": case.source_ids,
            "source_kind": case.source_kind,
            "recipe_hash": case.recipe_hash,
        }
    )


def validate_case(case: CaseVersion) -> None:
    case = CaseVersion.model_validate(case.model_dump(mode="python"))
    if case.intent.request_hash != canonical_hash(case.request):
        raise ValueError("changed request requires a new planned intent/case")
    if case.twin:
        t = case.twin
        if (
            canonical_hash(case.request) != t.shared_request_hash
            or canonical_hash(case.context) != t.shared_context_hash
            or canonical_hash(case.catalog) != t.shared_catalog_hash
            or catalog_schema_hash(case.catalog) != t.shared_schema_hash
            or twin_invariant_hash(case) != t.invariant_hash
            or t.half_behaviours.get(case.slot_id) != case.expected_behaviour
        ):
            raise ValueError("frozen twin contract mismatch")


def _diff(a, b, path=""):
    if type(a) != type(b):
        return {path}
    if isinstance(a, list):
        if len(a) != len(b):
            return {path}
        return {
            p
            for i, (left, right) in enumerate(zip(a, b))
            for p in _diff(left, right, path + "/" + str(i))
        }
    if isinstance(a, dict):
        return {
            p
            for key in set(a) | set(b)
            for p in (
                _diff(
                    a[key],
                    b[key],
                    path + "/" + key.replace("~", "~0").replace("/", "~1"),
                )
                if key in a and key in b
                else {path + "/" + key.replace("~", "~0").replace("/", "~1")}
            )
        }
    return set() if a == b else {path}


def validate_twins(a: CaseVersion, b: CaseVersion) -> None:

    validate_case(a)
    validate_case(b)
    if (
        a.twin is None
        or a.twin != b.twin
        or a.slot_id == b.slot_id
        or set(a.twin.half_behaviours) != {a.slot_id, b.slot_id}
    ):
        raise ValueError("both declared twin halves are required")
    for path in _diff(a.initial_world, b.initial_world):
        if not any(
            path == p or path.startswith(p + "/") for p in a.twin.permitted_world_paths
        ):
            raise ValueError("twin difference outside permitted world fields")


def validate_render_twins(a: CaseVersion, b: CaseVersion, ledger) -> None:

    from modules.datagen.runtime.rendering.renderer import verify_catalog

    validate_twins(a, b)
    verify_catalog(a, ledger)
    verify_catalog(b, ledger)
    if a.catalog_order_ref != b.catalog_order_ref:
        raise ValueError("twin original catalog order identity differs")


class PairRepairInvalidation(Contract):


    kind: Literal["pair_repair_invalidation"] = "pair_repair_invalidation"
    pair_id: Nonempty
    before_hashes: dict[Nonempty, Digest]
    after_hashes: dict[Nonempty, Digest]
    repair_admission_ref: ArtifactRef


def require_current_pair(case, ledger):
    if case.twin is None:
        return


    if case.case_version != 1:
        raise ValueError("repaired pair requires fresh paired generation; unavailable")
    cases = {r.case.case_hash: r.case for r in ledger.records("case")}
    for record in ledger.records("audit"):
        prior = cases.get(record.case_hash)
        if (
            any(g.name == "CASE_REPAIR_ADMISSION" for g in record.gates)
            and prior
            and prior.twin
            and prior.twin.pair_id == case.twin.pair_id
        ):
            raise ValueError("pair generation invalidated by durable repair admission")
        for gate in record.gates:
            if gate.name != "PAIR_GENERATION_INVALIDATED":
                continue
            for ref in gate.evidence_refs:
                invalid = PairRepairInvalidation.model_validate_json(
                    ledger.read_artifact(ref)
                )
                if invalid.pair_id == case.twin.pair_id:
                    raise ValueError(
                        "pair generation invalidated by repair; fresh paired generation unavailable"
                    )


def validate_repair(
    before: CaseVersion,
    after: CaseVersion,
    issue: FeedbackIssue,
    *,
    prior_solver_calls: tuple[ToolCall, ...] = (),
) -> set[str]:
    validate_case(before)
    validate_case(after)
    issue = _validate_issue(issue)
    if (
        issue.origin != "case"
        or issue.owner != "author"
        or issue.allowed_changes != SCOPES["case"]
    ):
        raise ValueError("only confirmed case faults authorize case repair")
    if (
        before.intent != after.intent
        or after.case_version != before.case_version + 1
        or after.case_version > 2
    ):
        raise ValueError("repair must create next version under frozen intent")
    a = before.model_dump(mode="json")
    b = after.model_dump(mode="json")
    changed = {key for key in a if a[key] != b[key]} - {"case_version"}
    if not changed or not changed.issubset(
        set(issue.allowed_changes) & set(before.intent.allowed_repairs)
    ):
        raise ValueError("changed goal/schema/source/recipe or unauthorized repair")
    if (
        "reference_calls" in changed
        and prior_solver_calls
        and after.reference_calls == prior_solver_calls
    ):
        raise ValueError("reference cannot be copied from prior solver output")
    if before.twin:
        for path in _diff(before.initial_world, after.initial_world):
            if not any(
                path == p or path.startswith(p + "/")
                for p in before.twin.permitted_world_paths
            ):
                raise ValueError("twin repair changed frozen world field")
    return invalidate(
        Change(
            kind="case",
            twin_slots=tuple(before.twin.half_behaviours) if before.twin else (),
        )
    )


def validate_retests(before, after, required, criteria_hash):
    by_name = {r.name: r for r in after}
    if not required or len(by_name) != len(after) or not required.issubset(by_name):
        raise ValueError("complete fresh retests are required")
    old_hashes = {r.input_hash for r in before}
    if any(
        r.criteria_hash != criteria_hash or r.input_hash in old_hashes for r in after
    ):
        raise ValueError("stale gate reuse or changed frozen criteria")
