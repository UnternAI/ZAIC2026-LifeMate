from __future__ import annotations

from collections.abc import Awaitable; from collections.abc import Callable
from typing import Literal; from typing import NotRequired; from typing import TypedDict

from langgraph.graph import END; from langgraph.graph import START; from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from modules.datagen.contracts.core import canonical_hash

from modules.datagen.contracts.repair import RejectedRepairFeedback; from modules.datagen.contracts.repair import StopReason; from modules.datagen.contracts.repair import ThinkingCandidate; from modules.datagen.contracts.repair import ThinkingCheck; from modules.datagen.contracts.repair import ThinkingRepairRequest; from modules.datagen.contracts.repair import ThinkingRepairRound

MAX_CANDIDATE_ATTEMPTS = 3
_FEEDBACK_REASON_LIMIT = 300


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
    return tuple(check.model_copy(update={
        "reason": check.reason[:_FEEDBACK_REASON_LIMIT],
        "evidence": check.evidence[:_FEEDBACK_REASON_LIMIT] if check.evidence else None,
    }) for check in checks)


def _passes(checks: tuple[ThinkingCheck, ...]) -> set[str]:
    return {check.criterion for check in checks if check.status == "pass"}


def _failure_pattern(checks: tuple[ThinkingCheck, ...]) -> tuple[tuple[str, str], ...]:
    return tuple((check.criterion, check.status) for check in checks if check.status != "pass")
