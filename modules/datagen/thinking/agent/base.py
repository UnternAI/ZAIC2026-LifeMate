from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable
from copy import copy
from dataclasses import replace
import json
from typing import Literal, TYPE_CHECKING

from modules.datagen.models import canonical_hash

from ..graphs.repair import MAX_REPAIRS, build_thinking_repair_graph
from ..model.repair import (
    FeedbackIssue,
    ThinkingCandidate,
    ThinkingCheck,
    ThinkingRepairRequest,
)
from ..model.verdict import (
    PromptVariant,
    ThinkingCheck as DomainCheck,
    ThinkingCriterion,
    ThinkingStatus,
    ThinkingVerdict,
)
from .shared import AgentMessages, action_stage, feedback_packet, vetting_packet

if TYPE_CHECKING:
    from lmgen.harness.backends import Decision, TeacherBackend
    from lmgen.providers.base import ChatResponse
    from lmgen.schemas.work import RoundCapture, Turn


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

    def __init__(
        self,
        teacher: TeacherBackend,
        *,
        env,
        tools,
        ctx,
        record,
        stops,
        halt,
        prompt_variant: PromptVariant = PromptVariant.CURRENT,
        max_repairs: int | None = None,
        candidate_rounds: int | None = None,
        prompt_pack_policy=None,
    ):
        self.teacher = teacher
        self.env = env
        self.tools = tools
        self.ctx = ctx
        self.record = record
        self.stops = stops
        self.halt = halt
        self.prompt_variant = prompt_variant
        self.max_repairs = max_repairs
        self.candidate_rounds = candidate_rounds
        self.prompt_pack_policy = prompt_pack_policy
        self.vet_metrics: Counter[str] = Counter()

    def check_served_model(self, profile, served):
        from lmgen.harness.backends import Halted

        expected = self.ctx.io.gctx.served_models.get(profile)
        if expected and served != expected:
            self.halt(
                "thinking_pilot_served_model_drift",
                {"profile": profile, "expected": expected, "served": served},
            )
            raise Halted("thinking_pilot_served_model_drift")

    async def review(
        self, capture: RoundCapture, decision: Decision, *, key: str
    ) -> tuple[ThinkingCheck, ...]:

        from lmgen.gates import TurnCtx
        from lmgen.harness.backends import send
        from lmgen.harness.loop import DECISION_GATES
        from lmgen.ledger.blobs import HashOnlyBlobs
        from lmgen.providers.base import ChatRequest
        from lmgen.providers.codec import ToolNameCodec
        from lmgen.schemas.work import ASK_TOOL

        teacher = self.teacher
        codec = ToolNameCodec(tool["function"]["name"] for tool in capture.tools)
        gates = (*DECISION_GATES, *self.ctx.io.turn_gates)
        gate_names = tuple(
            gate.__name__.removeprefix("turn_").upper() for gate in gates
        )
        turn = TurnCtx(
            gctx=replace(
                self.ctx.io.gctx, blobs=HashOnlyBlobs(), wire_names=codec.wire_names()
            ),
            capture=capture,
            tools=self.tools,
            env=self.env,
        )
        results = tuple(gate(turn, decision) for gate in gates)
        if tuple(result.name for result in results) != gate_names:
            raise ValueError("the pinned turn-gate identities changed")
        local = tuple(
            ThinkingCheck(
                criterion=result.name,
                status=result.status,
                reason=", ".join(result.reason_codes),
            )
            for result in results
        )
        profile = self.ctx.providers[self.ctx.critic_profile]
        packet = vetting_packet(capture, decision)
        stage = action_stage(decision.call, self.tools, ask_tool=ASK_TOOL)
        criteria, deterministic = self.messages.review_criteria(stage)
        packet["action_stage"] = stage
        schema = self.messages.vetting_schema(criteria=criteria)
        system = (
            self.messages.profile.vetting_instruction(
                criteria=criteria, variant=self.prompt_variant
            )
            + "\nCheck exactly these IDs, once each: "
            + ", ".join(criteria)
            + "\nReturn only a JSON object matching this schema. Omit an overall verdict.\n"
            + json.dumps(schema)
        )
        payload = json.dumps(packet, ensure_ascii=False, separators=(",", ":"))
        detailed = (
            getattr(self.prompt_pack_policy, "guide_version", None) == "detailed-v1"
        )
        if self.prompt_pack_policy is not None and not detailed:
            system = self.prompt_pack_policy.vetter(system, packet)


        consensus = await vetting_consensus(submit, criteria, metrics=self.vet_metrics)
        return (*local, *deterministic, *(consensus or ()))
