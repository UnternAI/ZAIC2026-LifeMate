from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Literal, NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from modules.datagen.models import canonical_hash

from ..model.repair import (
    CriterionState,
    RejectedRepairFeedback,
    StopReason,
    ThinkingCandidate,
    ThinkingCheck,
    ThinkingRepairRequest,
    ThinkingRepairRound,
)

MAX_REPAIRS = 3
MAX_CANDIDATE_ROUNDS = 3
_FEEDBACK_REASON_LIMIT = 2048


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
    return tuple(
        check.model_copy(
            update={
                "reason": check.reason[:_FEEDBACK_REASON_LIMIT],
                "evidence": check.evidence[:_FEEDBACK_REASON_LIMIT]
                if check.evidence
                else None,
            }
        )
        for check in checks
    )


def _passes(checks: tuple[ThinkingCheck, ...]) -> set[str]:
    return {check.criterion for check in checks if check.status == "pass"}


def _failure_pattern(checks: tuple[ThinkingCheck, ...]) -> tuple[tuple[str, str], ...]:
    return tuple(
        (check.criterion, check.status) for check in checks if check.status != "pass"
    )


def build_thinking_repair_graph(
    generate: Callable[[ThinkingRepairRequest], Awaitable[ThinkingCandidate]],
    vet: Callable[[ThinkingCandidate], Awaitable[tuple[ThinkingCheck, ...]]],
    *,
    criteria: tuple[str, ...],
    max_repairs: int | None = None,
    candidate_rounds: int | None = None,
    record: Callable[[ThinkingRepairRound], None] | None = None,
) -> CompiledStateGraph:

    criteria = tuple(criteria)
    criterion_set = set(criteria)
    if (
        not criteria
        or len(criterion_set) != len(criteria)
        or any(not c.strip() for c in criteria)
    ):
        raise ValueError(
            "thinking repair requires a nonempty fixed set of unique criterion IDs"
        )
    if candidate_rounds is not None:
        if max_repairs is not None:
            raise ValueError("choose candidate_rounds or legacy max_repairs, not both")
        if (
            type(candidate_rounds) is not int
            or not 1 <= candidate_rounds <= MAX_CANDIDATE_ROUNDS
        ):
            raise ValueError(
                f"candidate_rounds must be an integer from 1 to {MAX_CANDIDATE_ROUNDS}"
            )
        repair_limit = candidate_rounds - 1
    else:
        repair_limit = MAX_REPAIRS if max_repairs is None else max_repairs
        if type(repair_limit) is not int or not 0 <= repair_limit <= MAX_REPAIRS:
            raise ValueError(f"max_repairs must be an integer from 0 to {MAX_REPAIRS}")

    async def generate_node(state: ThinkingRepairState) -> dict:
        rounds = state.get("rounds", ())
        if not rounds:
            original = state.get("initial")
            if original is None:
                original = await generate(
                    ThinkingRepairRequest(
                        round_index=0, candidate_rounds=candidate_rounds
                    )
                )
            return {"original": original, "attempted": original}
        best = state["best_round"]
        last = rounds[-1]
        rejected = last.status == "rejected"
        fixed = tuple(
            check
            for round_ in rounds
            if round_.status == "accepted"
            for check in round_.fixed
        )
        rejections = tuple(
            RejectedRepairFeedback(
                round_index=round_.round_index,
                reason=round_.reason,
                issues=round_.issues,
                checks=_bounded(
                    tuple(check for check in round_.checks if check.status != "pass")
                ),
                regressed=_bounded(round_.regressed),
            )
            for round_ in rounds
            if round_.status == "rejected"
        )
        request = ThinkingRepairRequest(
            round_index=len(rounds),
            candidate_rounds=candidate_rounds,
            issues=tuple(
                issue
                for issue in best.issues
                if issue.criterion
                in {check.criterion for check in best.checks if check.status != "pass"}
            ),
            base=best.candidate,
            unresolved=_bounded(
                tuple(check for check in best.checks if check.status != "pass")
            ),
            preserve=_bounded(
                tuple(check for check in best.checks if check.status == "pass")
            ),
            fixed=_bounded(fixed),
            last_rejected=_bounded(
                tuple(check for check in last.checks if check.status != "pass")
            )
            if rejected
            else (),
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
        round_id = canonical_hash(
            {
                "scope_id": state["scope_id"],
                "round_index": round_index,
                "raw_output_hash": canonical_hash(candidate.raw_output),
                "content_hash": candidate.identity,
                "parent_round_id": best.round_id if best else None,
            }
        )
        status = "rejected"
        stop = None
        checks = fixed = regressed = ()
        if any(prior.candidate.identity == candidate.identity for prior in rounds):
            reason = stop = "repeated_candidate"
        else:
            verdict = await vet(candidate)
            typed = isinstance(verdict, (tuple, list)) and all(
                isinstance(check, ThinkingCheck) for check in verdict
            )
            by_criterion = (
                {check.criterion: check for check in verdict} if typed else {}
            )
            if (
                not typed
                or len(verdict) != len(criteria)
                or by_criterion.keys() != criterion_set
            ):
                checks = tuple(verdict) if typed else ()
                reason = stop = "invalid_verdict"
            else:
                checks = tuple(by_criterion[criterion] for criterion in criteria)
                previous_passes = _passes(best.checks) if best else set()
                current_passes = _passes(checks)
                regressed = tuple(
                    check
                    for check in checks
                    if check.criterion in previous_passes - current_passes
                )
                fixed = tuple(
                    check
                    for check in checks
                    if check.criterion in current_passes - previous_passes
                )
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

                active_issues = tuple(
                    check.issue
                    for check in checks
                    if check.status != "pass" and check.issue is not None
                )
                routed = any(
                    issue.origin != "solver"
                    or issue.owner != "generator"
                    or not issue.allowed_changes
                    for issue in active_issues
                )
                unknown = any(
                    check.status == "unknown" or check.issue.confidence != "confirmed"
                    for check in checks
                    if check.status != "pass" and check.issue is not None
                )
                if routed or unknown:
                    if best is not None:
                        status = "rejected"
                    reason = "owner_routing" if routed else "unresolved_evidence"
                    stop = "owner_routed" if routed else "blocked_unknown"
                elif current_passes == criterion_set:
                    stop = "all_pass"
                elif status == "rejected" and any(
                    _failure_pattern(prior.checks) == _failure_pattern(checks)
                    for prior in rounds
                ):
                    stop = "repeated_failure"

        if stop is None and round_index >= repair_limit:
            stop = "repair_budget_exhausted"
        advances = status != "rejected"
        audit = ThinkingRepairRound(
            scope_id=state["scope_id"],
            round_id=round_id,
            round_index=round_index,
            parent_round_id=best.round_id if best else None,
            candidate=candidate,
            assisted=round_index > 0,
            status=status,
            reason=reason,
            checks=checks,
            fixed=fixed if advances else (),
            regressed=regressed,
            best_round_id=round_id if advances else best.round_id if best else None,
            stop_reason=stop,
            candidate_rounds=candidate_rounds,
            issues=tuple(
                check.issue.model_copy(
                    update={
                        "before": tuple(
                            CriterionState(criterion=c.criterion, status=c.status)
                            for c in best.checks
                        )
                        if best
                        else (),
                        "after": tuple(
                            CriterionState(criterion=c.criterion, status=c.status)
                            for c in checks
                        ),
                    }
                )
                for check in checks
                if check.issue is not None
            ),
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
