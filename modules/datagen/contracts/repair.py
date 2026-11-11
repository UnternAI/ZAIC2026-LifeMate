from typing import Literal

from modules.datagen.contracts.core import Contract; from modules.datagen.contracts.core import Digest; from modules.datagen.contracts.core import Nonempty; from modules.datagen.contracts.core import canonical_hash


StopReason = Literal[
    "all_pass", "repair_budget_exhausted", "repeated_candidate", "repeated_failure", "invalid_verdict"
]


class ThinkingCandidate(Contract):
    raw_output: bytes
    content_hash: Digest | None = None

    @property
    def identity(self) -> str:
        return self.content_hash or canonical_hash(self.raw_output)


class ThinkingCheck(Contract):
    criterion: Nonempty
    status: Literal["pass", "fail", "unknown"]
    reason: Nonempty
    evidence: Nonempty | None = None


class RejectedRepairFeedback(Contract):
    round_index: int
    reason: Nonempty
    checks: tuple[ThinkingCheck, ...]
    regressed: tuple[ThinkingCheck, ...]


class ThinkingRepairRequest(Contract):
    round_index: int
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
        "baseline", "improvement", "regression", "no_improvement",
        "unknown_criteria", "invalid_verdict", "repeated_candidate"
    ]
    checks: tuple[ThinkingCheck, ...]
    fixed: tuple[ThinkingCheck, ...]
    regressed: tuple[ThinkingCheck, ...]
    best_round_id: Digest | None
    stop_reason: StopReason | None


class RepairFeedback(Contract):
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
