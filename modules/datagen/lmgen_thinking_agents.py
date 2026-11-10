from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from enum import StrEnum
import json
from typing import Literal, TYPE_CHECKING

from .models import Contract, canonical_hash
from .targeted_thinking import (
    PromptVariant, ThinkingCheck as DomainCheck, ThinkingCriterion, ThinkingStatus, ThinkingTask, ThinkingVerdict,
    criterion_ids, generation_instruction, vetting_instruction,
)
from .thinking_repair import (
    MAX_REPAIRS, RejectedRepairFeedback, ThinkingCandidate, ThinkingCheck, ThinkingRepairRequest,
    build_thinking_repair_graph,
)

if TYPE_CHECKING:
    from lmgen.harness.backends import Decision, TeacherBackend
    from lmgen.providers.base import ChatResponse
    from lmgen.schemas.work import RoundCapture, Turn


class VettingRejected(Exception):
    ...


def vetting_packet(capture: RoundCapture, decision: Decision) -> dict:

    return {
        "conversation": [
            {key: msg[key] for key in ("role", "content", "tool_calls", "tool_call_id") if key in msg}
            for msg in capture.messages
        ],
        "tools": capture.tools,
        "proposal": {"note": decision.note, "call": decision.call},
    }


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


def feedback_packet(request: ThinkingRepairRequest, proposal: dict) -> dict:

    def bounded(checks: tuple[ThinkingCheck, ...]) -> tuple[ThinkingCheck, ...]:
        return tuple(check.model_copy(update={
            "reason": check.reason[:160],
            "evidence": check.evidence[:160] if check.evidence else None,
        }) for check in checks)

    call = proposal["call"]
    earlier = request.rejections[:-1] if request.rejection_reason else request.rejections
    return RepairFeedback(
        round_index=request.round_index,
        best_note=(proposal["note"] or "")[:800],
        best_call_json_preview=(
            json.dumps(call, ensure_ascii=False, separators=(",", ":"))[:800] if call is not None else None
        ),
        open=bounded(request.unresolved),
        preserve=bounded(request.preserve),
        already_fixed=bounded(request.fixed),
        previous_regression=bounded(request.regressed),
        previous_rejected=bounded(request.last_rejected),
        previous_rejection=request.rejection_reason,
        earlier_rejections=tuple(entry.model_copy(update={
            "checks": bounded(entry.checks), "regressed": bounded(entry.regressed),
        }) for entry in earlier),
    ).model_dump(mode="json", exclude_none=True)


class ActionStage(StrEnum):
    READ = "read"
    CLARIFICATION = "clarification"
    MUTATION = "mutation"
    TERMINAL = "terminal"
    UNKNOWN = "unknown"


def action_stage(call: dict | None, tools: Mapping[str, dict], *, ask_tool: str) -> ActionStage:
    if call is None:
        return ActionStage.TERMINAL
    name = call.get("name")
    if not isinstance(name, str):
        return ActionStage.UNKNOWN
    if name == ask_tool:
        return ActionStage.CLARIFICATION
    kind = tools.get(name, {}).get("kind")
    if kind == "read":
        return ActionStage.READ
    if kind == "write":
        return ActionStage.MUTATION
    return ActionStage.UNKNOWN


def vetting_schema(task: ThinkingTask, *, criteria: tuple[ThinkingCriterion, ...] | None = None) -> dict:
    schema = ThinkingVerdict.model_json_schema()
    ids = list(map(str, criterion_ids(task) if criteria is None else criteria))
    schema["$defs"]["ThinkingCriterion"]["enum"] = ids
    schema["properties"]["checks"].update(minItems=len(ids), maxItems=len(ids))
    return schema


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

    def __init__(
        self, task: ThinkingTask, teacher: TeacherBackend, *, env, tools, ctx, record, stops, halt,
        prompt_variant: PromptVariant = PromptVariant.CURRENT, max_repairs: int = MAX_REPAIRS,
    ):
        self.task = task
        self.teacher = teacher
        self.env = env
        self.tools = tools
        self.ctx = ctx
        self.record = record
        self.stops = stops
        self.halt = halt
        self.prompt_variant = prompt_variant
        self.max_repairs = max_repairs
        self.vet_metrics: Counter[str] = Counter()

    def check_served_model(self, profile, served):
        from lmgen.harness.backends import Halted

        expected = self.ctx.io.gctx.served_models.get(profile)
        if expected and served != expected:
            self.halt("thinking_pilot_served_model_drift", {"profile": profile, "expected": expected, "served": served})
            raise Halted("thinking_pilot_served_model_drift")

    async def review(self, capture: RoundCapture, decision: Decision, *, key: str) -> tuple[ThinkingCheck, ...]:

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
        gate_names = tuple(gate.__name__.removeprefix("turn_").upper() for gate in gates)
        turn = TurnCtx(
            gctx=replace(self.ctx.io.gctx, blobs=HashOnlyBlobs(), wire_names=codec.wire_names()),
            capture=capture, tools=self.tools, env=self.env,
        )
        results = tuple(gate(turn, decision) for gate in gates)
        if tuple(result.name for result in results) != gate_names:
            raise ValueError("the pinned turn-gate identities changed")
        local = tuple(ThinkingCheck(
            criterion=result.name, status=result.status, reason=", ".join(result.reason_codes),
        ) for result in results)
        profile = self.ctx.providers[self.ctx.critic_profile]
        packet = vetting_packet(capture, decision)
        stage = action_stage(decision.call, self.tools, ask_tool=ASK_TOOL)
        criteria, deterministic = review_criteria(self.task, stage)
        packet["action_stage"] = stage
        schema = vetting_schema(self.task, criteria=criteria)
        system = (
            vetting_instruction(self.task, criteria=criteria, variant=self.prompt_variant)
            + "\nCheck exactly these IDs, once each: " + ", ".join(criteria)
            + "\nReturn only a JSON object matching this schema. Omit an overall verdict.\n"
            + json.dumps(schema)
        )
        payload = json.dumps(packet, ensure_ascii=False, separators=(",", ":"))


        consensus = await vetting_consensus(submit, criteria, metrics=self.vet_metrics)
        return (*local, *deterministic, *(consensus or ()))
