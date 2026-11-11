from __future__ import annotations

from decimal import Decimal
from typing import Literal

from pydantic import Field, model_validator

from modules.datagen.contracts.core import Contract, Digest, Nonempty, canonical_hash


class ImprovementPolicy(Contract):
    max_rounds: int = Field(default=3, ge=1, le=3)
    round_budget_usd: Decimal = Field(default=Decimal("0.55"), gt=0, le=Decimal("0.55"))
    synthetic_budget_usd: Decimal = Field(
        default=Decimal("0.35"), ge=0, le=Decimal("0.35")
    )
    native_budget_usd: Decimal = Field(
        default=Decimal("0.20"), ge=0, le=Decimal("0.20")
    )
    required_criteria: tuple[Nonempty, ...] = Field(min_length=1)
    language_policy: Literal["vietnamese_with_technical_terms.v1"] = (
        "vietnamese_with_technical_terms.v1"
    )
    student_target: Literal["4b"] = "4b"


class ImprovementRun(Contract):
    run_id: Nonempty
    parent_run_id: Nonempty | None = None
    control_version: Digest
    checker_hash: Digest
    runtime_hash: Digest
    model_profile_hash: Digest
    tuning_cohort_hash: Digest
    validation_cohort_hash: Digest
    split_receipt_hash: Digest
    policy: ImprovementPolicy


    @property
    def identity(self) -> str:
        return canonical_hash(self)


class CandidateProposal(Contract):
    candidate_version: Digest
    parent_version: Digest
    hypothesis: Hypothesis
    language_policy: Literal["vietnamese_with_technical_terms.v1"] = (
        "vietnamese_with_technical_terms.v1"
    )


class CriterionResult(Contract):
    criterion_id: Nonempty
    status: Literal["pass", "fail", "unknown"]
    evidence_hash: Digest
    reason: Nonempty


class ExperimentResult(Contract):
    run_identity: Digest
    candidate_version: Digest
    stage: Literal["preflight", "tuning", "validation"]
    cohort_hash: Digest
    checker_hash: Digest
    model_profile_hash: Digest
    criteria: tuple[CriterionResult, ...]
    objective_improved: bool
    full_gate_delta: int
    ask_correct_delta: int
    unauthorized_writes_delta: int
    premature_stops_delta: int
    redundant_reads_delta: int
    report_hash: Digest


class DecisionRequest(Contract):
    kind: Literal[
        "policy_change", "ambiguous_intent", "source_authority", "out_of_scope"
    ]
    question: Nonempty
    evidence_hashes: tuple[Digest, ...] = Field(min_length=1)


class HumanResolution(Contract):
    action: Literal["stop", "new_run_required"]
    reason: Nonempty
    decision_receipt_hash: Digest


class RoundRecord(Contract):
    round_index: int = Field(ge=1, le=3)
    proposal: CandidateProposal
    results: tuple[ExperimentResult, ...]
    outcome: Literal["rejected", "inconclusive", "promoted"]
    reason: Nonempty


class PromotionDecision(Contract):
    run_identity: Digest
    selected_version: Digest
    rollback_version: Digest
    outcome: Literal["promoted", "kept_control", "blocked", "human_decision"]
    reason: Nonempty
    evidence_hashes: tuple[Digest, ...] = ()


class TuningContext(Contract):


    run_identity: Digest
    control_version: Digest
    tuning_cohort_hash: Digest
    language_policy: Literal["vietnamese_with_technical_terms.v1"]
    round_index: int
    previous_tuning_results: tuple[ExperimentResult, ...] = ()
