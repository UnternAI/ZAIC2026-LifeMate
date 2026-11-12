from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable
import json
from typing import Literal, TYPE_CHECKING

from modules.datagen.contracts.repair import FeedbackIssue, ThinkingCheck
from modules.datagen.contracts.thinking import (
    ThinkingCheck as DomainCheck,
    ThinkingCriterion,
    ThinkingStatus,
    ThinkingVerdict,
)

if TYPE_CHECKING:
    from modules.datagen.runtime.providers.base import ChatResponse

Reviewer = Literal["primary", "challenge"]


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("Duplicate JSON object key")
    return obj


def _parse_verdict(
    content: str, criteria: tuple[ThinkingCriterion, ...]
) -> dict[ThinkingCriterion, DomainCheck]:
    verdict = ThinkingVerdict.model_validate(
        json.loads(content, object_pairs_hook=_unique_object)
    )
    by_criterion = {check.criterion_id: check for check in verdict.checks}
    if by_criterion.keys() != set(criteria):
        raise ValueError("Verdict must cover exactly the requested criterion IDs")
    return by_criterion


def _status_anchor(content, criteria):

    try:
        payload = json.loads(content or "", object_pairs_hook=_unique_object)
        rows = payload["checks"]
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            return None
        anchored = {
            ThinkingCriterion(row["criterion_id"]): ThinkingStatus(row["status"])
            for row in rows
        }
        if len(rows) != len(anchored) or set(anchored) != set(criteria):
            return None
        return anchored
    except (ValueError, KeyError, TypeError):
        return None
