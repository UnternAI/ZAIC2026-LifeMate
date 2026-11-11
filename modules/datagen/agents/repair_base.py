from __future__ import annotations

from collections import Counter
from copy import copy
from dataclasses import replace
import json
from typing import TYPE_CHECKING

from modules.datagen.contracts.core import canonical_hash
from modules.datagen.agents.vetting import Reviewer, vetting_consensus

from modules.datagen.graphs.repair import MAX_CANDIDATE_ATTEMPTS
from modules.datagen.graphs.repair import build_thinking_repair_graph
from modules.datagen.contracts.repair import ThinkingCandidate
from modules.datagen.contracts.repair import ThinkingCheck
from modules.datagen.contracts.repair import ThinkingRepairRequest
from modules.datagen.contracts.thinking import PromptVariant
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
