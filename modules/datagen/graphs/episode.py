from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated
from typing import Awaitable
from typing import Callable
from typing import Literal
from typing import Mapping
from typing import TypedDict
from pydantic import Field
from langgraph.graph import END
from langgraph.graph import START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from modules.datagen.agents.base import AgentPort
from modules.datagen.contracts.feedback import DiagnosisEvidence
from modules.datagen.contracts.feedback import RepairBudgets
from modules.datagen.contracts.feedback import diagnose
from modules.datagen.contracts.feedback import route
from modules.datagen.contracts.feedback import validate_case
from modules.datagen.contracts.feedback import validate_repair
from modules.datagen.contracts.feedback import validate_render_twins
from modules.datagen.contracts.feedback import require_current_pair
from modules.datagen.contracts.feedback import PairRepairInvalidation
from modules.datagen.checks.engine import AuditReceipts
from modules.datagen.checks.engine import CHECKER_HASH
from modules.datagen.checks.engine import CausalVerdictGen
from modules.datagen.checks.engine import CriteriaRegistry
from modules.datagen.checks.engine import GateCriteria
from modules.datagen.checks.engine import GateSuite
from modules.datagen.checks.engine import ProofPort
from modules.datagen.checks.engine import REQUIRED_GATES
from modules.datagen.checks.engine import SemanticReviewReceipt
from modules.datagen.checks.engine import SolverSourceReceipt
from modules.datagen.checks.engine import canonical_bytes
from modules.datagen.checks.engine import canonical_hash
from modules.datagen.checks.engine import dispatch_review
from modules.datagen.checks.engine import episode_verified
from modules.datagen.checks.engine import review_packets
from modules.datagen.checks.engine import strict_json
from modules.datagen.runtime.storage.ledger import LedgerError
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import AuditRecord
from modules.datagen.contracts.core import CaseDraftGen
from modules.datagen.contracts.core import CaseRecord
from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import DecisionGen
from modules.datagen.contracts.core import Digest
from modules.datagen.contracts.core import FeedbackIssue
from modules.datagen.contracts.core import GateResult
from modules.datagen.contracts.core import Nonempty
from modules.datagen.contracts.core import SemanticVerdictGen
from modules.datagen.contracts.core import SolverAttempt
from modules.datagen.contracts.core import VisiblePacket
from modules.datagen.contracts.core import provider_schema
from modules.datagen.contracts.core import render_field_spec
from modules.datagen.runtime.execution import LiveSession
from modules.datagen.runtime.execution import ReferenceReceipt
from modules.datagen.runtime.execution import Runtime
from modules.datagen.runtime.execution import RuntimeFailure
from modules.datagen.runtime.rendering.visibility import AUTHOR_INSTRUCTIONS
from modules.datagen.runtime.rendering.visibility import SOLVER_INSTRUCTIONS
from modules.datagen.runtime.rendering.visibility import project_author
from modules.datagen.runtime.rendering.visibility import project_solver


class GraphLimits(Contract):
    max_case_versions: Annotated[int, Field(ge=1, le=2)] = 2
    max_attempts_per_version: Literal[1] = 1
    max_solver_attempts: Annotated[int, Field(ge=1, le=40)] = 40
    max_decisions: Annotated[int, Field(ge=1, le=8)] = 8
    max_audits: Annotated[int, Field(ge=1, le=2)] = 2


def prompt_identity(registry: CriteriaRegistry) -> str:

    return canonical_hash(
        {
            "author": AUTHOR_INSTRUCTIONS,
            "solver": SOLVER_INSTRUCTIONS,
            "contracts": {
                m.__name__: {
                    "guide": render_field_spec(m),
                    "schema": provider_schema(m),
                }
                for m in (
                    CaseDraftGen,
                    DecisionGen,
                    SemanticVerdictGen,
                    CausalVerdictGen,
                )
            },
            "reviewers": sorted(
                (canonical_hash(c), c.semantic_instructions, c.causal_instructions)
                for c in registry.criteria
            ),
        }
    )


@dataclass(frozen=True)
class GraphPorts:
    ledger: object
    runtime: Runtime
    criteria_registry: CriteriaRegistry
    agent_factory: Callable[[str, str], AgentPort]
    repair_case: Callable[[CaseVersion, tuple], Awaitable[CaseVersion]] | None = None
    proof_ports: Mapping[str, ProofPort] | None = None
    world_preflight: Callable[[CaseVersion], tuple[str, ...]] | None = None


class PreflightReceipt(Contract):
    case_hash: Digest
    criteria_hash: Digest
    attempt_id: Nonempty
    audit_run_id: Nonempty
    reference_ref: ArtifactRef
    semantic: SemanticReviewReceipt
    receipt_ref: ArtifactRef


class RepairAdmission(Contract):
    before_case_hash: Digest
    after_case_hash: Digest
    criteria_hash: Digest
    authority_audit_id: Nonempty
    issue: FeedbackIssue


class GraphState(TypedDict, total=False):
    case: CaseVersion
    twin_peer: CaseVersion
    generate: bool
    preflight: PreflightReceipt
    attempt: SolverAttempt
    live: LiveSession
    sources: tuple[SolverSourceReceipt, ...]
    pending: DecisionGen
    criteria: GateCriteria
    audit: AuditReceipts
    audit_run_id: str
    results: tuple[GateResult, ...]
    issues: tuple
    proposal: str
    reason: str
    reaudit: bool
    redundant: bool
    pair_invalidated_slots: tuple[str, ...]


def _limits(ports, limits):
    checked = GraphLimits.model_validate(limits.model_dump(mode="python"))
    plan = ports.ledger.plan
    if any(
        getattr(checked, k) != getattr(plan, k)
        for k in (
            "max_case_versions",
            "max_solver_attempts",
            "max_decisions",
            "max_audits",
        )
    ):
        raise ValueError("graph limits differ from frozen plan")
    if plan.recipe.budget_hash != canonical_hash(checked):
        raise ValueError(
            "per-version attempt policy must be pinned in recipe budget identity"
        )
    if plan.recipe.prompt_hash != prompt_identity(ports.criteria_registry):
        raise ValueError("role prose/field guides differ from frozen prompt identity")
    GateSuite(ports.ledger, criteria_registry=ports.criteria_registry)
    if (
        ports.runtime.evidence_port is not ports.ledger
        or ports.runtime.max_decisions > checked.max_decisions
    ):
        raise ValueError("runtime must use this ledger and decision ceiling")
    return checked


def _criteria(ports, case):
    validate_case(case)
    plan = ports.ledger.plan
    if (
        case.recipe_hash != plan.recipe.digest()
        or case.slot_id not in plan.planned_slot_ids
    ):
        raise ValueError("unplanned case or changed recipe")
    if case.case_version > plan.max_case_versions:
        raise ValueError("case version ceiling exceeded")
    candidates = [
        c
        for c in ports.criteria_registry.criteria
        if c.catalog_hash == canonical_hash(case.catalog)
    ]
    if len(candidates) != 1:
        raise ValueError("catalog is not frozen in registry")
    selected = ports.criteria_registry.select(case.catalog, candidates[0])
    if case.case_version > 1:
        _require_repair_admission(ports, case, selected)
    return selected


def solver_attempt_id(case):


    return "blind-" + case.case_hash


async def _review(ports, role, scope, case, attempt, turn, criteria):
    agent = ports.agent_factory(role, attempt.attempt_id)

    async def run(packet, output_type):
        result = await agent.run(packet, output_type)
        verdict = _captured(ports, packet, output_type, result, attempt.attempt_id)
        supplied = packet.context["audit_evidence"]
        projection_ref = ArtifactRef(**supplied["projection"])
        packet_ref = ports.ledger.put_artifact(packet.request_bytes())
        allowed = [projection_ref, packet_ref]
        allowed.extend(ArtifactRef(**r) for r in supplied.get("prior", ()))
        allowed.extend(
            ArtifactRef(**r) for r in supplied.get("rollout", ()) if r is not None
        )
        if projection_ref not in verdict.evidence_refs or any(
            r not in allowed for r in verdict.evidence_refs
        ):
            raise ValueError("review evidence was not supplied to this isolated role")
        for ref in verdict.evidence_refs:
            ports.ledger.read_artifact(ref)
        return result

    return await dispatch_review(
        role=role,
        scope=scope,
        case=case,
        attempt=attempt,
        turn_index=turn,
        criteria=criteria,
        ledger=ports.ledger,
        run_agent=run,
    )


def _shell(case):
    return SolverAttempt(
        attempt_id=solver_attempt_id(case),
        slot_id=case.slot_id,
        case_hash=case.case_hash,
        recipe_hash=case.recipe_hash,
        environment_id="preflight-only-no-solver-environment",
        initial_packet=project_solver(case),
        decisions=(),
        final_state=None,
        final_state_hash=None,
        termination="running",
        evidence_refs=(),
    )


def _attempt_count(ports):


    ids = {solver_attempt_id(r.case) for r in ports.ledger.records("case")}
    ids.update(r.attempt.attempt_id for r in ports.ledger.records("attempt"))
    return sum(bool(ports.ledger.attempt_checkpoints(identity)) for identity in ids)


def _audit_starts(ports, case):
    return [
        r
        for r in ports.ledger.records("audit")
        if r.case_hash == case.case_hash
        and r.audit_run_id.startswith("audit-" + case.case_hash + "-")
        and r.audit_run_id.endswith("-started")
    ]


def _start_audit(ports, case, limits):
    if any(
        d.attempt_id == solver_attempt_id(case)
        and d.delivery in {"reserved", "dispatch_started", "delivery_unknown"}
        for d in ports.ledger.dispatches()
    ):
        raise ValueError("unreconciled delivery blocks another audit; no resend")
    starts = _audit_starts(ports, case)
    if len(starts) >= limits.max_audits:
        raise ValueError("whole audit run budget exhausted")
    run_id = "audit-" + case.case_hash + "-" + str(len(starts) + 1)
    prior = [r for r in ports.ledger.records("audit") if r.case_hash == case.case_hash]
    ports.ledger.record_evidence(
        AuditRecord(
            audit_run_id=run_id + "-started",
            case_hash=case.case_hash,
            attempt_id=solver_attempt_id(case),
            recipe_hash=case.recipe_hash,
            gates=(),
            supersedes=prior[-1].audit_run_id if prior else None,
        )
    )
    return run_id


def _finish_audit(ports, case, run_id, results):
    ports.ledger.record_evidence(
        AuditRecord(
            audit_run_id=run_id,
            case_hash=case.case_hash,
            attempt_id=solver_attempt_id(case),
            recipe_hash=case.recipe_hash,
            gates=tuple(results),
            supersedes=run_id + "-started",
        )
    )


def _verified_semantic(ports, case, attempt, criteria, receipt):

    verdict = GateSuite(
        ports.ledger, criteria_registry=ports.criteria_registry
    )._review(receipt, case, attempt, criteria)
    allowed = [receipt.projection_ref, receipt.packet_ref]
    if receipt.scope == "terminal":
        allowed.extend(
            ports.ledger.put_artifact(canonical_bytes(d.observation))
            for d in attempt.decisions
            if d.observation is not None
        )
    if receipt.projection_ref not in verdict.evidence_refs or any(
        r not in allowed for r in verdict.evidence_refs
    ):
        raise ValueError("scoped semantic cause lacks supplied independent evidence")
    for ref in verdict.evidence_refs:
        ports.ledger.read_artifact(ref)
    return verdict


def _require_repair_admission(ports, case, criteria):
    predecessors = [
        r.case
        for r in ports.ledger.records("case")
        if r.case.slot_id == case.slot_id
        and r.case.case_version == case.case_version - 1
    ]
    if len(predecessors) != 1:
        raise ValueError("subsequent version has no authoritative predecessor")
    admissions = [
        r
        for r in ports.ledger.records("audit")
        if r.audit_run_id == "repair-" + case.case_hash
    ]
    if len(admissions) != 1:
        raise ValueError("subsequent version has no persisted genuine repair admission")
    record = admissions[0]
    before = predecessors[0]
    if (
        record.case_hash != before.case_hash
        or record.attempt_id != solver_attempt_id(before)
        or record.recipe_hash != case.recipe_hash
        or len(record.gates) != 1
    ):
        raise ValueError("repair admission predecessor binding mismatch")
    gate = record.gates[0]
    if (
        gate.name != "CASE_REPAIR_ADMISSION"
        or gate.status != "pass"
        or gate.checker_hash != CHECKER_HASH
        or gate.criteria_hash != canonical_hash(criteria)
        or len(gate.evidence_refs) != 1
    ):
        raise ValueError("repair admission requires fixed checked evidence")
    admission = RepairAdmission.model_validate_json(
        ports.ledger.read_artifact(gate.evidence_refs[0])
    )
    if (
        admission.before_case_hash != before.case_hash
        or admission.after_case_hash != case.case_hash
        or admission.criteria_hash != canonical_hash(criteria)
        or gate.input_hash != canonical_hash(admission)
        or record.supersedes != admission.authority_audit_id
    ):
        raise ValueError("repair admission does not bind exact subsequent version")
    authority = _repair_authority(ports, before, case, admission.issue, criteria)
    if authority != admission.authority_audit_id:
        raise ValueError("repair authority differs from persisted admission")


def _record_repair_admission(ports, before, after, issue, criteria):
    authority = _repair_authority(ports, before, after, issue, criteria)
    admission = RepairAdmission(
        before_case_hash=before.case_hash,
        after_case_hash=after.case_hash,
        criteria_hash=canonical_hash(criteria),
        authority_audit_id=authority,
        issue=issue,
    )
    ref = ports.ledger.put_artifact(canonical_bytes(admission))
    gate = GateResult(
        name="CASE_REPAIR_ADMISSION",
        status="pass",
        reason_codes=("authorized_substantive_repair",),
        input_hash=canonical_hash(admission),
        checker_hash=CHECKER_HASH,
        criteria_hash=canonical_hash(criteria),
        evidence_refs=(ref,),
    )
    ports.ledger.record_evidence(
        AuditRecord(
            audit_run_id="repair-" + after.case_hash,
            case_hash=before.case_hash,
            attempt_id=solver_attempt_id(before),
            recipe_hash=before.recipe_hash,
            gates=(gate,),
            supersedes=authority,
        )
    )


def _failure(exc, **state):
    return {**state, "proposal": "blocked_infra", "reason": str(exc)}
