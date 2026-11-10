from __future__ import annotations

from collections import Counter
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import replace
from enum import StrEnum
import json
from typing import Literal, TYPE_CHECKING

from .models import canonical_hash
from .targeted_thinking import (
    ThinkingCheck as DomainCheck, ThinkingCriterion, ThinkingStatus, ThinkingTask, ThinkingVerdict,
    criterion_ids, generation_instruction, vetting_instruction,
)
from .thinking_repair import (
    ThinkingCandidate, ThinkingCheck, ThinkingRepairRequest, build_thinking_repair_graph,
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


async def vetting_consensus(
    submit: Callable[[Reviewer, bool], Awaitable[ChatResponse]], criteria: tuple[ThinkingCriterion, ...],
    *, metrics: Counter[str] | None = None,
) -> tuple[ThinkingCheck, ...] | None:
    if metrics is None:
        metrics = Counter()
    reviews = []
    for reviewer in ("primary", "challenge"):
        for format_retry in (False, True):
            if format_retry:
                metrics["format_retries"] += 1
            response = await submit(reviewer, format_retry)
            if response.finish_reason == "stop":
                try:
                    review = _parse_verdict(response.content or "", criteria)
                except ValueError:
                    pass
                else:
                    if format_retry:
                        metrics["format_recovered"] += 1
                    reviews.append(review)
                    break
            elif response.finish_reason != "length":
                metrics["review_unusable_finish"] += 1
                return None
            metrics["format_invalid"] += 1
        else:
            metrics["format_unresolved"] += 1
            return None

    primary, challenge = reviews
    checks = []
    for criterion in criteria:
        first, second = primary[criterion], challenge[criterion]
        status = first.status if first.status == second.status else ThinkingStatus.UNKNOWN
        if first.status != second.status:
            metrics["consensus_disagreements"] += 1
        reason = (
            f"primary {first.status}: {first.expected[:36]} [{first.evidence[:24]}] | "
            f"challenge {second.status}: {second.expected[:36]} [{second.evidence[:24]}]"
        )
        checks.append(ThinkingCheck(criterion=criterion, status=status, reason=reason))
    return tuple(checks)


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
        self.vet_metrics: Counter[str] = Counter()

    def check_served_model(self, profile, served):
        from lmgen.harness.backends import Halted

        expected = self.ctx.io.gctx.served_models.get(profile)
        if expected and served != expected:
            self.halt("thinking_pilot_served_model_drift", {"profile": profile, "expected": expected, "served": served})
            raise Halted("thinking_pilot_served_model_drift")
