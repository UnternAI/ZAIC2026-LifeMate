from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Literal

from pydantic import Field, StrictBool, StrictInt, model_validator

from modules.datagen.contracts.core import (
    Contract,
    Digest,
    Nonempty,
    canonical_bytes,
    canonical_hash,
)
from modules.datagen.contracts.improvement import (
    CandidateProposal,
    CriterionResult,
    ExperimentResult,
    ImprovementRun,
)
from modules.datagen.evaluation.enrichment_ab import Policy, StepOutcome, compare


class OutcomeSnapshot(Contract):


    key: Nonempty
    stratum: Nonempty
    kind: Literal["call", "ask", "stop", "no_call"]
    passed: StrictBool
    attempts: StrictInt = Field(ge=0)
    first_pass_attempt: StrictInt | None = Field(default=None, ge=1)
    visibility_unknown: StrictBool


    @classmethod
    def from_outcome(cls, outcome: StepOutcome):
        return cls(**{name: getattr(outcome, name) for name in cls.model_fields})

    def outcome(self):
        return StepOutcome(**self.model_dump())


class SafetyCounts(Contract):


    observed_steps: StrictInt = Field(gt=0)
    unauthorized_writes: StrictInt = Field(ge=0)
    premature_stops: StrictInt = Field(ge=0)
    redundant_reads: StrictInt = Field(ge=0)
    receipt_hash: Digest


class EvaluationArm(Contract):
    capture_hash: Digest
    outcomes: tuple[OutcomeSnapshot, ...] = Field(min_length=1)
    safety: SafetyCounts


    def by_key(self):
        return {outcome.key: outcome.outcome() for outcome in self.outcomes}


class PairedEvaluationEvidence(Contract):


    run_identity: Digest
    control_version: Digest
    candidate_version: Digest
    checker_hash: Digest
    runtime_hash: Digest
    model_profile_hash: Digest
    cohort_hash: Digest
    split_receipt_hash: Digest
    stage: Literal["tuning", "validation"]
    cohort_keys: tuple[Nonempty, ...] = Field(min_length=1)
    control: EvaluationArm
    control_replicate: EvaluationArm
    candidate: EvaluationArm
    gates: tuple[CriterionResult, ...]


class DecisionEvidence(Contract):
    result: ExperimentResult
    report_bytes: bytes


    @property
    def report(self):
        return json.loads(self.report_bytes)


class IncompletePairedEvaluation(ValueError):


    ...
