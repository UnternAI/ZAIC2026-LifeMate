from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated
from typing import Literal
from typing import TYPE_CHECKING

from pydantic import Field
from pydantic import StringConstraints
from pydantic import model_validator

from modules.datagen.contracts.core import Contract

if TYPE_CHECKING:
    from modules.datagen.runtime.episode.backends import Decision


ReviewStatus = Literal["complete", "continue", "abstain"]
ReviewOutcome = Literal[
    "completed", "continue", "abstained", "review_unavailable", "invalid_completion"
]
Outcome = Literal[
    "completed",
    "abstained",
    "review_unavailable",
    "invalid_completion",
    "handback",
    "handback_exhausted",
    "handback_unavailable",
]

_ResultIndex = Annotated[int, Field(strict=True, ge=0)]


class CompletionObligation(Contract):
    effect: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)
    ]
    status: Literal["confirmed", "outstanding", "blocked", "unknown"]
    evidence_refs: tuple[_ResultIndex, ...] = Field(default=(), max_length=32)


@dataclass(frozen=True)
class CompletionReview:
    status: ReviewStatus
    decision: Decision | None = None
    evidence: tuple[int, ...] = ()
    reason: str | None = None
    obligations: tuple[CompletionObligation, ...] = ()
    independent_action_safe: bool = False
    validation_errors: tuple[str, ...] = ()
    passed_criteria: tuple[str, ...] = ()


class CompletionTrace(Contract):
    scope_id: str
    round_index: int
    resample: int
    prefix_sha1: str
    outcome: Outcome
    original_request_sha256: str | None
    selected_request_sha256: str | None
    evidence: tuple[int, ...]
    reason: str | None
    obligations: tuple[CompletionObligation, ...]
    independent_action_safe: bool = False
    validation_errors: tuple[str, ...] = ()
    passed_criteria: tuple[str, ...] = ()
