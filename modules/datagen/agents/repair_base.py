from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable; from collections.abc import Callable
from dataclasses import replace
import json
from typing import Literal; from typing import TYPE_CHECKING

from modules.datagen.contracts.core import canonical_hash

from modules.datagen.graphs.repair import MAX_CANDIDATE_ATTEMPTS; from modules.datagen.graphs.repair import build_thinking_repair_graph
from modules.datagen.contracts.repair import ThinkingCandidate; from modules.datagen.contracts.repair import ThinkingCheck; from modules.datagen.contracts.repair import ThinkingRepairRequest
from modules.datagen.contracts.thinking import PromptVariant; from modules.datagen.contracts.thinking import ThinkingCheck as DomainCheck; from modules.datagen.contracts.thinking import ThinkingCriterion; from modules.datagen.contracts.thinking import ThinkingStatus; from modules.datagen.contracts.thinking import ThinkingVerdict
from modules.datagen.agents.prompts.profiles import AgentMessages; from modules.datagen.agents.prompts.profiles import action_stage; from modules.datagen.agents.prompts.profiles import feedback_packet; from modules.datagen.agents.prompts.profiles import vetting_packet

if TYPE_CHECKING:
    from modules.datagen.runtime.episode.backends import Decision; from modules.datagen.runtime.episode.backends import TeacherBackend
    from modules.datagen.runtime.providers.base import ChatResponse
    from modules.datagen.contracts.episodes.work import RoundCapture; from modules.datagen.contracts.episodes.work import Turn


class VettingRejected(Exception):
    ...


Reviewer = Literal["primary", "challenge"]


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(pairs) != len(obj):
        raise ValueError("Duplicate JSON object key")
    return obj


def _parse_verdict(content: str, criteria: tuple[ThinkingCriterion, ...]) -> dict[ThinkingCriterion, DomainCheck]:
    verdict = ThinkingVerdict.model_validate(json.loads(content, object_pairs_hook=_unique_object))
    by_criterion = {check.criterion_id: check for check in verdict.checks}
    if by_criterion.keys() != set(criteria):
        raise ValueError("Verdict must cover exactly the requested criterion IDs")
    return by_criterion


class ThinkingAgent:


    turn_gated = True
    messages: AgentMessages

    def __init__(
        self, teacher: TeacherBackend, *, env, tools, ctx, record, stops, halt,
        prompt_variant: PromptVariant = PromptVariant.CURRENT, max_candidate_attempts: int = MAX_CANDIDATE_ATTEMPTS,
        compose_skills: bool = False,
    ):
        self.teacher = teacher
        self.env = env
        self.tools = tools
        self.ctx = ctx
        self.record = record
        self.stops = stops
        self.halt = halt
        self.prompt_variant = prompt_variant
        self.max_candidate_attempts = max_candidate_attempts
        if type(compose_skills) is not bool:
            raise TypeError("compose_skills must be a boolean")
        self.compose_skills = compose_skills
        self.skill_selections = []
        self.vet_metrics: Counter[str] = Counter()

    def check_served_model(self, profile, served):
        from modules.datagen.runtime.episode.backends import Halted

        expected = self.ctx.io.gctx.served_models.get(profile)
        if expected and served != expected:
            self.halt("thinking_pilot_served_model_drift", {"profile": profile, "expected": expected, "served": served})
            raise Halted("thinking_pilot_served_model_drift")
