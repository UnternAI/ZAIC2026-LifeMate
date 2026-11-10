from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from modules.datagen.models import Contract, Digest, Nonempty, canonical_hash

MAX_REPAIRS = 3
_FEEDBACK_REASON_LIMIT = 300
StopReason = Literal[
    "all_pass", "repair_budget_exhausted", "repeated_candidate", "repeated_failure", "invalid_verdict"
]


class ThinkingCandidate(Contract):
    raw_output: bytes
    content_hash: Digest | None = None

    @property
    def identity(self) -> str:
        return self.content_hash or canonical_hash(self.raw_output)


class ThinkingCheck(Contract):
    criterion: Nonempty
    status: Literal["pass", "fail", "unknown"]
    reason: Nonempty
    evidence: Nonempty | None = None


class RejectedRepairFeedback(Contract):
    round_index: int
    reason: Nonempty
    checks: tuple[ThinkingCheck, ...]
    regressed: tuple[ThinkingCheck, ...]


class ThinkingRepairRequest(Contract):
    round_index: int
    base: ThinkingCandidate | None = None
    unresolved: tuple[ThinkingCheck, ...] = ()
    preserve: tuple[ThinkingCheck, ...] = ()
    fixed: tuple[ThinkingCheck, ...] = ()
    last_rejected: tuple[ThinkingCheck, ...] = ()
    regressed: tuple[ThinkingCheck, ...] = ()
    rejection_reason: str | None = None
    rejections: tuple[RejectedRepairFeedback, ...] = ()


class ThinkingRepairRound(Contract):
    scope_id: Nonempty
    round_id: Digest
    round_index: int
    parent_round_id: Digest | None
    candidate: ThinkingCandidate
    assisted: bool
    status: Literal["baseline", "accepted", "rejected"]
    reason: Literal[
        "baseline", "improvement", "regression", "no_improvement",
        "unknown_criteria", "invalid_verdict", "repeated_candidate"
    ]
    checks: tuple[ThinkingCheck, ...]
    fixed: tuple[ThinkingCheck, ...]
    regressed: tuple[ThinkingCheck, ...]
    best_round_id: Digest | None
    stop_reason: StopReason | None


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


def build_thinking_repair_graph(
    generate: Callable[[ThinkingRepairRequest], Awaitable[ThinkingCandidate]],
    vet: Callable[[ThinkingCandidate], Awaitable[tuple[ThinkingCheck, ...]]],
    *,
    criteria: tuple[str, ...],
    max_repairs: int = MAX_REPAIRS,
    record: Callable[[ThinkingRepairRound], None] | None = None,
) -> CompiledStateGraph:

    criteria = tuple(criteria)
    criterion_set = set(criteria)
    if not criteria or len(criterion_set) != len(criteria) or any(not c.strip() for c in criteria):
        raise ValueError("thinking repair requires a nonempty fixed set of unique criterion IDs")
    if type(max_repairs) is not int or not 0 <= max_repairs <= MAX_REPAIRS:
        raise ValueError(f"max_repairs must be an integer from 0 to {MAX_REPAIRS}")

    async def generate_node(state: ThinkingRepairState) -> dict:
        rounds = state.get("rounds", ())
        if not rounds:
            original = state.get("initial")
            if original is None:
                original = await generate(ThinkingRepairRequest(round_index=0))
            return {"original": original, "attempted": original}
        best = state["best_round"]
        last = rounds[-1]
        rejected = last.status == "rejected"
        fixed = tuple(check for round_ in rounds if round_.status == "accepted" for check in round_.fixed)
        rejections = tuple(
            RejectedRepairFeedback(
                round_index=round_.round_index,
                reason=round_.reason,
                checks=_bounded(tuple(check for check in round_.checks if check.status != "pass")),
                regressed=_bounded(round_.regressed),
            )
            for round_ in rounds if round_.status == "rejected"
        )
        request = ThinkingRepairRequest(
            round_index=len(rounds),
            base=best.candidate,
            unresolved=_bounded(tuple(check for check in best.checks if check.status != "pass")),
            preserve=_bounded(tuple(check for check in best.checks if check.status == "pass")),
            fixed=_bounded(fixed),
            last_rejected=_bounded(tuple(check for check in last.checks if check.status != "pass")) if rejected else (),
            regressed=_bounded(last.regressed) if rejected else (),
            rejection_reason=last.reason if rejected else None,
            rejections=rejections,
        )
        return {"attempted": await generate(request)}

    async def vet_node(state: ThinkingRepairState) -> dict:
        candidate = state["attempted"]
        rounds = state.get("rounds", ())
        round_index = len(rounds)
        best = state.get("best_round")
        round_id = canonical_hash({
            "scope_id": state["scope_id"], "round_index": round_index,
            "raw_output_hash": canonical_hash(candidate.raw_output), "content_hash": candidate.identity,
            "parent_round_id": best.round_id if best else None,
        })
        status = "rejected"
        stop = None
        checks = fixed = regressed = ()
        if any(prior.candidate.identity == candidate.identity for prior in rounds):
            reason = stop = "repeated_candidate"
        else:
            verdict = await vet(candidate)
            by_criterion = {check.criterion: check for check in verdict}
            if len(verdict) != len(criteria) or by_criterion.keys() != criterion_set:
                checks = tuple(verdict)
                reason = stop = "invalid_verdict"
            else:
                checks = tuple(by_criterion[criterion] for criterion in criteria)
                previous_passes = _passes(best.checks) if best else set()
                current_passes = _passes(checks)
                regressed = tuple(check for check in checks
                                  if check.criterion in previous_passes - current_passes)
                fixed = tuple(check for check in checks if check.criterion in current_passes - previous_passes)
                if best is None:
                    status, reason, fixed = "baseline", "baseline", ()
                elif regressed:
                    reason = "regression"
                elif any(check.status == "unknown" for check in checks):
                    reason = "unknown_criteria"
                elif fixed:
                    status, reason = "accepted", "improvement"
                else:
                    reason = "no_improvement"

                if current_passes == criterion_set:
                    stop = "all_pass"
                elif status == "rejected" and any(
                    _failure_pattern(prior.checks) == _failure_pattern(checks) for prior in rounds
                ):
                    stop = "repeated_failure"

        if stop is None and round_index >= max_repairs:
            stop = "repair_budget_exhausted"
        advances = status != "rejected"
        audit = ThinkingRepairRound(
            scope_id=state["scope_id"], round_id=round_id, round_index=round_index,
            parent_round_id=best.round_id if best else None, candidate=candidate, assisted=round_index > 0,
            status=status, reason=reason, checks=checks, fixed=fixed if advances else (), regressed=regressed,
            best_round_id=round_id if advances else best.round_id if best else None,
            stop_reason=stop,
        )
        if record is not None:
            record(audit)
        update = {"rounds": (*rounds, audit)}
        if advances:
            update.update(best=candidate, best_round=audit)
        if stop is not None:
            update["stop_reason"] = stop
        return update

    def route(state: ThinkingRepairState) -> Literal["generate", "finish"]:
        return "finish" if "stop_reason" in state else "generate"

    graph = StateGraph(ThinkingRepairState, input_schema=ThinkingRepairInput)
    graph.add_node("generate", generate_node)
    graph.add_node("vet", vet_node)
    graph.add_edge(START, "generate")
    graph.add_edge("generate", "vet")
    graph.add_conditional_edges("vet", route, {"generate": "generate", "finish": END})
    return graph.compile()
