from __future__ import annotations

from typing import NotRequired, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from modules.datagen.contracts.improvement import (
    CandidateProposal,
    DecisionRequest,
    ExperimentResult,
    HumanResolution,
    ImprovementRun,
    PromotionDecision,
    RoundRecord,
    TuningContext,
)


class ImprovementPorts(Protocol):
    async def admit_round(
        self, run: ImprovementRun, round_index: int, operation_key: str
    ) -> bool:

        ...

    async def propose(
        self, context: TuningContext, operation_key: str
    ) -> CandidateProposal | DecisionRequest: ...

    async def evaluate(
        self,
        run: ImprovementRun,
        proposal: CandidateProposal,
        stage: str,
        operation_key: str,
    ) -> ExperimentResult: ...

    async def promote(self, decision: PromotionDecision, operation_key: str) -> None:

        ...


class ImprovementState(TypedDict):
    run: ImprovementRun
    round_index: NotRequired[int]
    records: NotRequired[tuple[RoundRecord, ...]]
    proposal: NotRequired[CandidateProposal]
    results: NotRequired[tuple[ExperimentResult, ...]]
    request: NotRequired[DecisionRequest]
    human_resolution: NotRequired[HumanResolution]
    decision: NotRequired[PromotionDecision]
    route: NotRequired[str]


def _check(
    run: ImprovementRun,
    proposal: CandidateProposal,
    result: ExperimentResult,
    stage: str,
) -> str | None:
    expected_cohort = (
        run.validation_cohort_hash if stage == "validation" else run.tuning_cohort_hash
    )
    if (
        result.run_identity != run.identity
        or result.candidate_version != proposal.candidate_version
        or result.stage != stage
        or result.cohort_hash != expected_cohort
        or result.checker_hash != run.checker_hash
        or result.model_profile_hash != run.model_profile_hash
    ):
        return "evidence_identity_mismatch"
    criteria = [item.criterion_id for item in result.criteria]
    if len(set(criteria)) != len(criteria) or set(criteria) != set(
        run.policy.required_criteria
    ):
        return "incomplete_criteria"
    if any(item.status == "fail" for item in result.criteria):
        return "criteria_failed"
    if any(item.status == "unknown" for item in result.criteria):
        return "criteria_unknown"
    if (
        result.full_gate_delta < 0
        or result.ask_correct_delta < 0
        or result.unauthorized_writes_delta > 0
        or result.premature_stops_delta > 0
        or result.redundant_reads_delta > 0
    ):
        return "regression"
    if stage != "preflight" and not result.objective_improved:
        return "objective_not_improved"
    return None
