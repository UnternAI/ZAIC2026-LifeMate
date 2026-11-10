from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
import json
from typing import TYPE_CHECKING

from modules.datagen.models import Contract
from ...graphs.repair import RejectedRepairFeedback, ThinkingCheck, ThinkingRepairRequest

from .contracts import ThinkingCriterion, ThinkingVerdict
from .prompt import PromptProfile

if TYPE_CHECKING:
    from lmgen.harness.backends import Decision
    from lmgen.schemas.work import RoundCapture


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


@dataclass(frozen=True)
class AgentMessages:
    profile: PromptProfile


    def vetting_schema(self, *, criteria: tuple[ThinkingCriterion, ...] | None = None) -> dict:
        schema = ThinkingVerdict.model_json_schema()
        ids = list(map(str, self.profile.criteria if criteria is None else criteria))
        schema["$defs"]["ThinkingCriterion"]["enum"] = ids
        schema["properties"]["checks"].update(minItems=len(ids), maxItems=len(ids))
        return schema
