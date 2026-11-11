from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from typing import Annotated, Literal, Protocol

from pydantic import Field, JsonValue, model_validator

from modules.datagen.contracts.core import (
    ArtifactRef,
    Contract,
    Digest,
    Nonempty,
    ToolCall,
    canonical_hash,
)
from modules.datagen.contracts.episodes.work import (
    ASK_TOOL,
    Rollout,
    RoundCapture,
    Track,
)
from modules.datagen.contracts.repair import ThinkingCheck
from modules.datagen.contracts.native import canonical_hash as native_hash

Count = Annotated[int, Field(strict=True, ge=0)]
Status = Literal["pass", "fail", "unknown"]
ReviewDelivery = Literal["response_captured", "confirmed_not_sent", "delivery_unknown"]


class ReviewRequest(Contract):


    attempt_id: Nonempty
    case_id: Nonempty
    track: Track
    round: Count
    reviewer_id: Nonempty
    required_criteria: tuple[Nonempty, ...] = Field(min_length=1)
    messages: tuple[dict[str, JsonValue], ...]
    tools: tuple[dict[str, JsonValue], ...]
    call: ToolCall | None
    finish_reason: str | None


class ReviewReceipt(Contract):


    reviewer_id: Nonempty
    packet_sha256: Digest
    delivery: ReviewDelivery
    checks: tuple[ThinkingCheck, ...] = ()
    capture_refs: tuple[ArtifactRef, ...] = ()
    requested_model: str | None = None
    served_model: str | None = None
    reason_codes: tuple[Nonempty, ...] = ()


class ReviewerPort(Protocol):


    reviewer_id: str

    async def review(self, request: ReviewRequest) -> ReviewReceipt: ...


class ReplayStep(Protocol):
    call: dict | None
    result: dict | None
    validate: dict | None


class ReplayPort(Protocol):


    def capture(self) -> RoundCapture: ...

    def step(self, student_text: str) -> ReplayStep: ...

    def state_hash(self) -> str: ...

    def tool_calls(self) -> Sequence[dict]: ...


class ReviewStopped(RuntimeError):


    def __init__(
        self, reason: Literal["budget_exhausted", "delivery_unknown", "not_admitted"]
    ):
        self.reason = reason
        super().__init__(reason)


class TurnReview(Contract):
    round: Count
    tool: str | None
    required_criteria: tuple[Nonempty, ...] = Field(min_length=1)
    reviewer_ids: tuple[Nonempty, Nonempty]
    receipts: tuple[ReviewReceipt, ...] = ()


    @property
    def complete(self) -> bool:
        return (
            len(self.receipts) == 2
            and {r.reviewer_id for r in self.receipts} == set(self.reviewer_ids)
            and all(
                r.delivery == "response_captured"
                and len(r.checks) == len(self.required_criteria)
                and {c.criterion for c in r.checks} == set(self.required_criteria)
                for r in self.receipts
            )
        )

    @property
    def status(self) -> Status:
        if not self.complete:
            return "unknown"
        by_reviewer = [
            {c.criterion: c.status for c in receipt.checks} for receipt in self.receipts
        ]


        agreed = {
            left if left == right else "unknown"
            for criterion in self.required_criteria
            for left, right in [(by_reviewer[0][criterion], by_reviewer[1][criterion])]
        }
        if "fail" in agreed:
            return "fail"
        return "pass" if agreed == {"pass"} else "unknown"


def _same_capture(actual: RoundCapture, expected: RoundCapture) -> bool:
    return (actual.round, actual.prompt_sha1, actual.messages, actual.tools) == (
        expected.round,
        expected.prompt_sha1,
        expected.messages,
        expected.tools,
    )
