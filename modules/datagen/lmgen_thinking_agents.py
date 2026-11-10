from __future__ import annotations

from dataclasses import replace
import json
from typing import TYPE_CHECKING

from pydantic import ValidationError

from .models import canonical_hash
from .targeted_thinking import ThinkingTask, ThinkingVerdict, criterion_ids, generation_instruction, vetting_instruction
from .thinking_repair import (
    ThinkingCandidate, ThinkingCheck, ThinkingRepairRequest, build_thinking_repair_graph,
)

if TYPE_CHECKING:
    from lmgen.harness.backends import Decision, TeacherBackend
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


def feedback_packet(request: ThinkingRepairRequest, proposal: dict) -> dict:

    return {
        "best_proposal": {"note": (proposal["note"] or "")[:800], "call": proposal["call"]},
        "open": [{"criterion": check.criterion, "reason": check.reason[:160]} for check in request.unresolved],
        "preserve": [check.criterion for check in request.preserve],
        "already_fixed": [check.criterion for check in request.fixed],
        "previous_regression": [check.criterion for check in request.regressed],
        "previous_rejected": [
            {"criterion": check.criterion, "reason": check.reason[:120]} for check in request.last_rejected
        ],
        "previous_rejection": request.rejection_reason,
    }


def vetting_schema(task: ThinkingTask) -> dict:
    schema = ThinkingVerdict.model_json_schema()
    ids = list(map(str, criterion_ids(task)))
    schema["$defs"]["ThinkingCriterion"]["enum"] = ids
    schema["properties"]["checks"].update(minItems=len(ids), maxItems=len(ids))
    return schema


class ThinkingAgent:


    turn_gated = True

    def __init__(self, task: ThinkingTask, teacher: TeacherBackend, *, env, tools, ctx, record, stops, halt):
        self.task = task
        self.teacher = teacher
        self.env = env
        self.tools = tools
        self.ctx = ctx
        self.record = record
        self.stops = stops
        self.halt = halt

    def check_served_model(self, profile, served):
        from lmgen.harness.backends import Halted

        expected = self.ctx.io.gctx.served_models.get(profile)
        if expected and served != expected:
            self.halt("thinking_pilot_served_model_drift", {"profile": profile, "expected": expected, "served": served})
            raise Halted("thinking_pilot_served_model_drift")
