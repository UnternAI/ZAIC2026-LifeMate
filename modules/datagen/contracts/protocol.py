from __future__ import annotations

from typing import Literal
from pydantic import Field
from pydantic import model_validator
from modules.datagen.contracts.core import Contract

ProtocolCriterion = Literal["ONE_CALL", "JSON_ARGS", "TOOL_KNOWN"]
ProtocolCode = Literal[
    "ok", "multi_call", "bad_arguments", "meta_tool_call", "unknown_tool", "unresolved"
]


class ProtocolCheck(Contract):
    criterion: ProtocolCriterion
    status: Literal["pass", "fail", "unknown"]
    reason_codes: tuple[ProtocolCode, ...] = Field(min_length=1, max_length=2)

    @model_validator(mode="after")
    def valid_codes(self):
        allowed = {
            "ONE_CALL": {"multi_call"},
            "JSON_ARGS": {"bad_arguments"},
            "TOOL_KNOWN": {"meta_tool_call", "unknown_tool"},
        }
        expected = (
            {"ok"}
            if self.status == "pass"
            else {"unresolved"}
            if self.status == "unknown"
            else allowed[self.criterion]
        )
        if not set(self.reason_codes) <= expected or len(set(self.reason_codes)) != len(
            self.reason_codes
        ):
            raise ValueError("reason codes must match criterion and status")
        return self


class ProtocolTrace(Contract):
    prefix_sha256: str
    namespace: int
    local_resample: int
    decision_request_sha256: str | None = None
    checks: tuple[ProtocolCheck, ...] = Field(max_length=3)
    feedback_sha256: str | None = None
    failed_criteria: tuple[ProtocolCriterion, ...] = Field(max_length=3)
    passed_criteria: tuple[ProtocolCriterion, ...] = Field(max_length=3)
