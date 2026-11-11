from decimal import Decimal
from typing import Annotated, Literal

from pydantic import Field, model_validator

from modules.datagen.contracts.core import ArtifactRef, Contract, Digest, Nonempty

Count = Annotated[int, Field(ge=0)]
Code = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_.-]{0,95}$")]
Evidence = Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]


class FeedbackRecord(Contract):
    schema_version: Literal["1"] = "1"
    feedback_id: Nonempty
    case_hash: Digest
    attempt_id: Nonempty
    source_version: Nonempty
    adapter_version: Nonempty
    policy_version: Nonempty
    criterion: Code
    taxonomy: Code
    resolution: Literal["confirmed", "unresolved"]
    pattern: Code
    provenance: Code
    source_split: Literal["train", "invented"]
    observed_ref: ArtifactRef
    expected_ref: ArtifactRef
    evidence_refs: Evidence
    repair_diff_hash: Digest | None = None
    regression_codes: tuple[Code, ...] = ()
    cost_usd: Annotated[Decimal, Field(ge=0)] | None = None
    supersedes: Nonempty | None = None


class Lesson(Contract):


    feedback_id: Nonempty
    criterion: Code
    pattern: Code
    provenance: Code
    taxonomy: Code


class CurriculumPolicy(Contract):
    schema_version: Literal["1"] = "1"
    version: Nonempty
    mode: Literal["uniform", "adaptive"] = "uniform"
    exploration: Annotated[float, Field(ge=0, le=1)] = 0.2
    coverage_floor: Annotated[float, Field(ge=0, le=1)] = Field(
        default=0.05,
        description="Probability floor for residual sampling; does not guarantee realized coverage.",
    )
    minimum_slots_per_arm: Count = Field(
        default=0,
        description="Guaranteed realized slots per arm, shared by uniform and adaptive schedules.",
    )


class CurriculumArm(Contract):
    arm_id: Code
    attempts: Count = 0
    audited_valid_nonredundant: Count = 0
    quality_passes: Count = 0
    difficulty: Annotated[float, Field(ge=0, le=1)]
    novelty: Annotated[float, Field(ge=0, le=1)]
    cost_usd: Annotated[Decimal, Field(ge=0)] | None = None
    audit_refs: tuple[ArtifactRef, ...] = ()

    @model_validator(mode="after")
    def counts(self):
        if self.attempts and not self.audit_refs:
            raise ValueError("observed curriculum counts require audit evidence")
        if (
            self.audited_valid_nonredundant > self.quality_passes
            or self.quality_passes > self.attempts
        ):
            raise ValueError(
                "yield must be audited, quality-valid and bounded by attempts"
            )
        return self


class StrategyAssignment(Contract):
    schema_version: Literal["1"] = "1"
    assignment_id: Nonempty
    policy: CurriculumPolicy
    seed: int
    slots: tuple[Nonempty, ...]
    arms: tuple[CurriculumArm, ...]
    probabilities: tuple[float, ...] = Field(
        description="Residual sampling probabilities after reserving guaranteed per-arm slots."
    )
    selected_arms: tuple[Code, ...]

    @model_validator(mode="after")
    def dimensions(self):
        ids = tuple(a.arm_id for a in self.arms)
        if (
            not ids
            or len(set(ids)) != len(ids)
            or len(set(self.slots)) != len(self.slots)
        ):
            raise ValueError("unique arms and slots required")
        if len(self.probabilities) != len(ids) or len(self.selected_arms) != len(
            self.slots
        ):
            raise ValueError("assignment dimensions differ")
        if (
            any(not 0 <= p <= 1 for p in self.probabilities)
            or abs(sum(self.probabilities) - 1) > 1e-9
        ):
            raise ValueError("invalid assignment probabilities")
        if any(
            self.selected_arms.count(arm_id) < self.policy.minimum_slots_per_arm
            for arm_id in ids
        ):
            raise ValueError("assignment violates realized per-arm slot minimum")
        if not set(self.selected_arms) <= set(ids):
            raise ValueError("unknown assigned arm")
        return self


class PolicyComponents(Contract):


    scheduler: Digest
    lesson_retrieval: Digest
    repair: Digest
    checker: Digest
    budget: Digest


class PanelStratum(Contract):
    stratum: Code
    attempted: Annotated[int, Field(gt=0)]
    valid_nonredundant: Count

    @model_validator(mode="after")
    def counts(self):
        if self.valid_nonredundant > self.attempted:
            raise ValueError("stratum yield exceeds attempts")
        return self


class ValidationPanel(Contract):
    cohort: Literal["stable", "fresh"]
    strata: Annotated[tuple[PanelStratum, ...], Field(min_length=1)]
    panel_id: Nonempty
    case_hashes: Annotated[tuple[Digest, ...], Field(min_length=1)]
    strategy_hash: Digest
    checker_hash: Digest
    budget_hash: Digest
    hard_valid: bool
    attempted: Annotated[int, Field(gt=0)]
    valid_nonredundant: Count
    regressions: Count = 0
    evidence_refs: Evidence

    @model_validator(mode="after")
    def counts(self):
        if (
            self.valid_nonredundant > self.attempted
            or self.regressions > self.attempted
        ):
            raise ValueError("panel counts exceed attempts")
        if len({s.stratum for s in self.strata}) != len(self.strata):
            raise ValueError("unique strata required")
        if (
            sum(s.attempted for s in self.strata) != self.attempted
            or sum(s.valid_nonredundant for s in self.strata) != self.valid_nonredundant
        ):
            raise ValueError("strata must partition panel counts")
        if len(self.case_hashes) != self.attempted:
            raise ValueError("one validation attempt per unique panel case required")
        if len(set(self.case_hashes)) != len(self.case_hashes):
            raise ValueError("panel cases must be unique")
        return self


class ShadowReceipt(Contract):


    authority: Literal["recommendation_only"] = "recommendation_only"
    schema_version: Literal["1"] = "1"
    receipt_id: Nonempty
    previous: PolicyComponents
    proposed: PolicyComponents
    selection_case_hashes: tuple[Digest, ...]
    panels: tuple[ValidationPanel, ...]
    decision: Literal["promote", "rollback"]
    active_strategy_hash: Digest
    reasons: tuple[Code, ...]
    student_effect: Literal["unmeasured"] = "unmeasured"


class StudentMetricReceipt(Contract):


    schema_version: Literal["1"] = "1"
    receipt_id: Nonempty
    shadow_receipt_hash: Digest
    student_hash: Digest
    dataset_release_hash: Digest
    adapter_hash: Digest
    renderer_hash: Digest
    config_hash: Digest
    evaluation_hash: Digest
    metric: Code
    delta: float
    evidence_refs: Evidence
