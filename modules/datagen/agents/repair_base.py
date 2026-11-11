from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable
from collections.abc import Callable
from copy import copy
from dataclasses import replace
import json
from typing import Literal
from typing import TYPE_CHECKING

from modules.datagen.contracts.core import canonical_hash

from modules.datagen.graphs.repair import MAX_CANDIDATE_ATTEMPTS
from modules.datagen.graphs.repair import build_thinking_repair_graph
from modules.datagen.contracts.repair import FeedbackIssue
from modules.datagen.contracts.repair import ThinkingCandidate
from modules.datagen.contracts.repair import ThinkingCheck
from modules.datagen.contracts.repair import ThinkingRepairRequest
from modules.datagen.contracts.thinking import PromptVariant
from modules.datagen.contracts.thinking import ThinkingCheck as DomainCheck
from modules.datagen.contracts.thinking import ThinkingCriterion
from modules.datagen.contracts.thinking import ThinkingStatus
from modules.datagen.contracts.thinking import ThinkingVerdict
from modules.datagen.agents.prompts.profiles import AgentMessages
from modules.datagen.agents.prompts.profiles import action_stage
from modules.datagen.agents.prompts.profiles import feedback_packet
from modules.datagen.agents.prompts.profiles import vetting_packet

if TYPE_CHECKING:
    from modules.datagen.runtime.episode.backends import Decision
    from modules.datagen.runtime.episode.backends import TeacherBackend
    from modules.datagen.runtime.providers.base import ChatResponse
    from modules.datagen.contracts.episodes.work import RoundCapture
    from modules.datagen.contracts.episodes.work import Turn


class VettingRejected(Exception):
    ...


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


class ThinkingAgent:


    turn_gated = True
    messages: AgentMessages


    def check_served_model(self, profile, served):
        from modules.datagen.runtime.episode.backends import Halted

        expected = self.ctx.io.gctx.served_models.get(profile)
        if expected and served != expected:
            self.halt(
                "thinking_pilot_served_model_drift",
                {"profile": profile, "expected": expected, "served": served},
            )
            raise Halted("thinking_pilot_served_model_drift")
