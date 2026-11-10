from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import Field, StringConstraints, model_validator

from .models import Contract


class ThinkingTask(StrEnum):
    UPDATE_OR_CREATE = "update_or_create"
    SINGLE_OR_BULK = "single_or_bulk"


class PromptVariant(StrEnum):
    CURRENT = "current"
    TUNED = "tuned"


class ThinkingCriterion(StrEnum):
    VISIBLE_EVIDENCE = "visible_evidence"
    TARGET_BINDING = "target_binding"
    REQUIRED_INPUTS = "required_inputs"
    WRITE_AUTHORIZATION = "write_authorization"
    OPERATION_IDENTITY = "operation_identity"
    MUTATION_SCOPE = "mutation_scope"


class ThinkingStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    UNKNOWN = "unknown"


def criterion_ids(task: ThinkingTask) -> tuple[ThinkingCriterion, ...]:
    return (*_COMMON_RUBRIC, *_TASK_RUBRIC[task])


_BriefText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]


class ThinkingVerdict(Contract):
    checks: tuple[ThinkingCheck, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_criteria(self) -> ThinkingVerdict:
        if len({check.criterion_id for check in self.checks}) != len(self.checks):
            raise ValueError("criterion IDs must be unique")
        return self

    def passes(self, task: ThinkingTask) -> bool:
        return {check.criterion_id for check in self.checks} == set(criterion_ids(task)) and all(
            check.status == ThinkingStatus.PASS for check in self.checks
        )
