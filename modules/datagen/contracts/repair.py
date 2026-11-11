from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from modules.datagen.contracts.core import Contract, Digest, Nonempty, canonical_hash


StopReason = Literal[
    "all_pass",
    "repair_budget_exhausted",
    "repeated_candidate",
    "repeated_failure",
    "invalid_verdict",
    "owner_routed",
    "blocked_unknown",
]


class ThinkingCandidate(Contract):
    raw_output: bytes
    content_hash: Digest | None = None

    @property
    def identity(self) -> str:
        return self.content_hash or canonical_hash(self.raw_output)


FeedbackOrigin = Literal[
    "case",
    "source",
    "solver",
    "reviewer",
    "checker",
    "renderer",
    "transport",
    "curriculum",
]
FeedbackOwner = Literal[
    "generator", "author", "reviewer", "checker", "renderer", "transport", "curriculum"
]
_Detail = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2048)
]
_Label = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)
]


class CriterionState(Contract):
    criterion: Nonempty
    status: Literal["pass", "fail", "unknown"]


class FeedbackIssue(Contract):


    criterion: Nonempty
    observed: _Detail
    expected: _Detail
    evidence: _Detail | None = None
    evidence_refs: tuple[_Detail, ...] = Field(default=(), max_length=16)
    origin: FeedbackOrigin
    owner: FeedbackOwner
    confidence: Literal["confirmed", "suspected", "unknown"] = "confirmed"
    allowed_changes: tuple[_Label, ...] = Field(default=(), max_length=16)
    invariants: tuple[_Label, ...] = Field(default=(), max_length=32)
    required_retests: tuple[_Label, ...] = Field(default=(), max_length=32)
    before: tuple[CriterionState, ...] = Field(default=(), max_length=64)
    after: tuple[CriterionState, ...] = Field(default=(), max_length=64)


class ThinkingCheck(Contract):
    criterion: Nonempty
    status: Literal["pass", "fail", "unknown"]
    reason: Nonempty
    evidence: Nonempty | None = None
    issue: FeedbackIssue | None = None

    @model_validator(mode="after")
    def matching_issue(self):
        if self.issue is not None and self.issue.criterion != self.criterion:
            raise ValueError("feedback issue must identify the checked criterion")
        return self


class RejectedRepairFeedback(Contract):
    issues: tuple[FeedbackIssue, ...] = ()
    round_index: int
    reason: Nonempty
    checks: tuple[ThinkingCheck, ...]
    regressed: tuple[ThinkingCheck, ...]


class ThinkingRepairRequest(Contract):
    round_index: int
    max_candidate_attempts: int | None = Field(default=None, strict=True, ge=1, le=3)
    issues: tuple[FeedbackIssue, ...] = ()
    base: ThinkingCandidate | None = None
    unresolved: tuple[ThinkingCheck, ...] = ()
    preserve: tuple[ThinkingCheck, ...] = ()
    fixed: tuple[ThinkingCheck, ...] = ()
    last_rejected: tuple[ThinkingCheck, ...] = ()
    regressed: tuple[ThinkingCheck, ...] = ()
    rejection_reason: str | None = None
    rejections: tuple[RejectedRepairFeedback, ...] = ()


class ThinkingRepairRound(Contract):
    scope_id: Nonempty
    round_id: Digest
    round_index: int
    parent_round_id: Digest | None
    candidate: ThinkingCandidate
    assisted: bool
    status: Literal["baseline", "accepted", "rejected"]
    reason: Literal[
        "baseline",
        "improvement",
        "regression",
        "no_improvement",
        "unknown_criteria",
        "invalid_verdict",
        "repeated_candidate",
        "owner_routing",
        "unresolved_evidence",
    ]
    checks: tuple[ThinkingCheck, ...]
    fixed: tuple[ThinkingCheck, ...]
    regressed: tuple[ThinkingCheck, ...]
    best_round_id: Digest | None
    stop_reason: StopReason | None
    max_candidate_attempts: int | None = Field(default=None, strict=True, ge=1, le=3)
    issues: tuple[FeedbackIssue, ...] = ()


class RepairFeedback(Contract):
    max_candidate_attempts: int | None = Field(default=None, strict=True, ge=1, le=3)
    issues: tuple[FeedbackIssue, ...] = ()
    round_index: int
    best_note: str
    best_call_json_preview: str | None
    open: tuple[ThinkingCheck, ...]
    preserve: tuple[ThinkingCheck, ...]
    already_fixed: tuple[ThinkingCheck, ...]
    previous_regression: tuple[ThinkingCheck, ...]
    previous_rejected: tuple[ThinkingCheck, ...]
    previous_rejection: str | None
    earlier_rejections: tuple[RejectedRepairFeedback, ...]
