from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from modules.datagen.contracts.core import canonical_hash

from modules.datagen.contracts.repair import (
    CriterionState,
    RejectedRepairFeedback,
    StopReason,
    ThinkingCandidate,
    ThinkingCheck,
    ThinkingRepairRequest,
    ThinkingRepairRound,
)

MAX_CANDIDATE_ATTEMPTS = 3
_FEEDBACK_REASON_LIMIT = 2048


class ThinkingRepairInput(TypedDict):
    scope_id: str
    initial: NotRequired[ThinkingCandidate]


class ThinkingRepairState(ThinkingRepairInput):
    original: NotRequired[ThinkingCandidate]
    attempted: NotRequired[ThinkingCandidate]
    best: NotRequired[ThinkingCandidate]
    best_round: NotRequired[ThinkingRepairRound]
    rounds: NotRequired[tuple[ThinkingRepairRound, ...]]
    stop_reason: NotRequired[StopReason]


def _bounded(checks: tuple[ThinkingCheck, ...]) -> tuple[ThinkingCheck, ...]:
    return tuple(
        check.model_copy(
            update={
                "reason": check.reason[:_FEEDBACK_REASON_LIMIT],
                "evidence": check.evidence[:_FEEDBACK_REASON_LIMIT]
                if check.evidence
                else None,
            }
        )
        for check in checks
    )


def _passes(checks: tuple[ThinkingCheck, ...]) -> set[str]:
    return {check.criterion for check in checks if check.status == "pass"}


def _failure_pattern(checks: tuple[ThinkingCheck, ...]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (check.criterion, check.status) for check in checks if check.status != "pass"
    )
