from __future__ import annotations

from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Sequence
from copy import deepcopy
import json
from typing import TYPE_CHECKING
from typing import NotRequired
from typing import Protocol
from typing import TypedDict

from langgraph.graph import END
from langgraph.graph import START
from langgraph.graph import StateGraph
from langgraph.graph.state import CompiledStateGraph

from modules.datagen.contracts.completion import CompletionObligation
from modules.datagen.contracts.completion import CompletionReview
from modules.datagen.contracts.completion import CompletionTrace
from modules.datagen.contracts.completion import Outcome
from modules.datagen.contracts.completion import ReviewOutcome
from modules.datagen.contracts.completion import ReviewStatus

if TYPE_CHECKING:
    from modules.datagen.runtime.episode.backends import Backend
    from modules.datagen.runtime.episode.backends import Decision
    from modules.datagen.contracts.episodes.work import RoundCapture
    from modules.datagen.contracts.episodes.work import Turn


class CompletionUnavailable(Exception):
    ...


class _Capture(Protocol):
    messages: list[dict]


class _Decision(Protocol):
    call: dict | None
    finish_reason: str | None
    issues: tuple[str, ...]
    note: str | None
    request_sha256: str | None
    student_text: str
    raw_message: dict | None


class _ReviewState(TypedDict):
    capture: _Capture
    proposal: _Decision
    prior: Sequence[object]
    key: str
    review: NotRequired[CompletionReview]
    selected: NotRequired[_Decision]
    outcome: NotRequired[ReviewOutcome]


Specialist = Callable[..., Awaitable[CompletionReview]]
Retry = Callable[..., Awaitable["Decision"]]


def _normal_decision(decision: _Decision) -> bool:
    return decision.finish_reason in ("stop", "tool_calls") and not decision.issues


def _visible_results(
    capture: _Capture, indices: tuple[int, ...], *, successful: bool
) -> bool:
    latest_user = max(
        (
            i
            for i, message in enumerate(capture.messages)
            if message.get("role") == "user"
        ),
        default=-1,
    )
    if latest_user < 0 or len(set(indices)) != len(indices):
        return False
    for index in indices:
        if type(index) is not int or not latest_user < index < len(capture.messages):
            return False
        message = capture.messages[index]
        content = message.get("content")
        if (
            message.get("role") != "tool"
            or not isinstance(content, str)
            or not content.strip()
        ):
            return False
        if not successful:
            continue
        try:
            result = json.loads(content)
        except ValueError:
            return False
        if (
            not isinstance(result, dict)
            or not result
            or result.get("ok") is False
            or result.get("error")
        ):
            return False
    return True


def _consistent_evidence(capture: _Capture, review: CompletionReview) -> bool:
    obligations = review.obligations
    confirmed_refs = tuple(
        {
            i
            for entry in obligations
            if entry.status == "confirmed"
            for i in entry.evidence_refs
        }
    )
    return (
        len({entry.effect.casefold() for entry in obligations}) == len(obligations)
        and all(
            entry.evidence_refs
            and len(set(entry.evidence_refs)) == len(entry.evidence_refs)
            for entry in obligations
            if entry.status == "confirmed"
        )
        and {i for entry in obligations for i in entry.evidence_refs}
        == set(review.evidence)
        and _visible_results(capture, review.evidence, successful=False)
        and _visible_results(capture, confirmed_refs, successful=True)
    )


def _valid_completion(
    capture: _Capture, proposal: _Decision, review: CompletionReview
) -> bool:
    decision = review.decision
    return bool(
        decision is not None
        and _normal_decision(decision)
        and decision.call is None
        and decision.finish_reason == "stop"
        and (decision.note or "").strip()
        and decision.student_text
        and "<tool_call" not in decision.student_text
        and decision.request_sha256
        and decision.request_sha256 != proposal.request_sha256
        and decision.raw_message
        and not decision.raw_message.get("tool_calls")
        and review.obligations
        and all(entry.status == "confirmed" for entry in review.obligations)
        and _consistent_evidence(capture, review)
    )


def build_completion_graph(
    specialist: Specialist, *, semantic_boundaries: bool = False
) -> CompiledStateGraph:


    async def review_node(state: _ReviewState) -> dict:
        try:
            review = await specialist(
                deepcopy(state["capture"]),
                deepcopy(state["proposal"]),
                deepcopy(state["prior"]),
                key=state["key"],
            )
        except CompletionUnavailable as exc:
            return {
                "outcome": "review_unavailable",
                "review": CompletionReview("abstain", reason=str(exc)),
            }
        return {"review": review}

    def select_node(state: _ReviewState) -> dict:
        proposal, review = state["proposal"], state["review"]
        if "outcome" in state:
            return {"selected": proposal}
        if review.status == "complete":
            if proposal.call is not None:
                return {"outcome": "invalid_completion", "selected": proposal}
            if _valid_completion(state["capture"], proposal, review):
                return {"outcome": "completed", "selected": review.decision}
            return {"outcome": "invalid_completion", "selected": proposal}
        statuses = {entry.status for entry in review.obligations}
        may_continue = (
            review.status == "continue"
            and review.decision is None
            and "outstanding" in statuses
            and statuses
            <= (
                {"confirmed", "outstanding", "blocked"}
                if semantic_boundaries and review.independent_action_safe
                else {"confirmed", "outstanding"}
            )
            and _consistent_evidence(state["capture"], review)
        )
        outcome = "continue" if may_continue else "abstained"
        return {"outcome": outcome, "selected": proposal}

    graph = StateGraph(_ReviewState)
    graph.add_node("review", review_node)
    graph.add_node("select", select_node)
    graph.add_edge(START, "review")
    graph.add_edge("review", "select")
    graph.add_edge("select", END)
    return graph.compile()


class CompletionBackend:


    def __init__(
        self,
        solver: Backend,
        specialist: Specialist,
        retry: Retry,
        *,
        scope_id: str,
        record: Callable[[CompletionTrace], None] | None = None,
        semantic_boundaries: bool = False,
    ):
        self._solver = solver
        self._graph = build_completion_graph(
            specialist, semantic_boundaries=semantic_boundaries
        )
        self._semantic_boundaries = semantic_boundaries
        self._retry = retry
        self._scope_id = scope_id
        self._record = record
        self._handback_used = False
        self.turn_gated = solver.turn_gated
