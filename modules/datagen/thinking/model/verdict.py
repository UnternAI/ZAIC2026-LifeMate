from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field, StringConstraints, model_validator

from modules.datagen.models import Contract


class ThinkingTask(StrEnum):
    UPDATE_OR_CREATE = "update_or_create"
    SINGLE_OR_BULK = "single_or_bulk"
    TEMPORAL = "temporal"
    FIDELITY = "fidelity"


class ActionStage(StrEnum):
    READ = "read"
    CLARIFICATION = "clarification"
    MUTATION = "mutation"
    TERMINAL = "terminal"
    UNKNOWN = "unknown"


class PromptVariant(StrEnum):
    CURRENT = "current"
    TUNED = "tuned"
    EXPERT = "expert"


class ThinkingCriterion(StrEnum):
    VISIBLE_EVIDENCE = "visible_evidence"
    TARGET_BINDING = "target_binding"
    REQUIRED_INPUTS = "required_inputs"
    WRITE_AUTHORIZATION = "write_authorization"
    OPERATION_IDENTITY = "operation_identity"
    MUTATION_SCOPE = "mutation_scope"
    TEMPORAL_DERIVATION = "temporal_derivation"
    ARGUMENT_FIDELITY = "argument_fidelity"


class ThinkingStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


_BriefText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class ThinkingCheck(Contract):
    criterion_id: ThinkingCriterion
    status: ThinkingStatus
    observed: _BriefText = Field(description="What the proposal did or asserted")
    expected: _BriefText = Field(description="What the visible input and criterion support")
    evidence: _BriefText = Field(description="Specific visible evidence location or missing evidence")


class ThinkingVerdict(Contract):
    checks: tuple[ThinkingCheck, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_criteria(self) -> ThinkingVerdict:
        if len({check.criterion_id for check in self.checks}) != len(self.checks):
            raise ValueError("criterion IDs must be unique")
        return self

    def passes(self, criteria: tuple[ThinkingCriterion, ...]) -> bool:
        return {check.criterion_id for check in self.checks} == set(criteria) and all(
            check.status == ThinkingStatus.PASS for check in self.checks
        )
