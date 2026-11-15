from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field
from typing import TYPE_CHECKING
from typing import Any
from typing import TypedDict

from langgraph.graph import END
from langgraph.graph import START
from langgraph.graph import StateGraph
from pydantic import BaseModel
from pydantic import ValidationError

from modules.datagen.contracts.native import Contract
from modules.datagen.contracts.native import canonical_hash
from modules.datagen.runtime.episode.backends import send
from modules.datagen.sources.curriculum.blueprint import FeedbackIssue
from modules.datagen.runtime.providers.base import ChatRequest
from modules.datagen.agents.native import load_prompt
from modules.datagen.contracts.episodes.gen import AppSpecGen
from modules.datagen.contracts.episodes.gen import BlueprintGen
from modules.datagen.contracts.episodes.gen import RequestGen
from modules.datagen.contracts.episodes.gen import RestyleGen
from modules.datagen.contracts.episodes.gen import WorldGen

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from modules.datagen.pipelines.native.runner import RunCtx
    from modules.datagen.sources.curriculum.blueprint import Blueprint
    from modules.datagen.sources.curriculum.cells import Cell
    from modules.datagen.world.appspec import AppSpec
    from modules.datagen.world.appspec import StyleKnobs
    from modules.datagen.world.rename import RenameMap
    from modules.datagen.world.state import WorldSpec


class DomainCard(Contract):


    id: str
    domain: str
    group: str
    purpose: str
    capabilities: tuple[str, ...]


class WriterError(Exception):


    def __init__(self, issues: Sequence[FeedbackIssue]):
        self.issues = list(issues)
        super().__init__("; ".join(i.message for i in self.issues))


@dataclass
class WriterCtx:


    run: RunCtx
    key: str
    case: str = "c2"
    sent: int = field(default=0)
    last_content: str | None = None
    effort: str = "low"
    recover_capture: bool = False
    request_guard: Callable[[ChatRequest], None] | None = None

    def next_key(self) -> str:
        k = f"{self.key}/{self.sent}"
        self.sent += 1
        return k


def _apps_view(apps: Sequence[AppSpec]) -> list[dict]:
    return [
        {
            "catalog": a.catalog_entry(),
            "collections": [c.model_dump(mode="json") for c in a.collections],
            "tool_effects": {t.name: t.effect.model_dump(mode="json") for t in a.tools},
        }
        for a in apps
    ]


async def restyle(
    entry: dict, rmap: RenameMap, ctx: WriterCtx, feedback: Sequence[FeedbackIssue] = ()
) -> RestyleGen:

    packet = {"app": entry}
    return await ask_json(ctx, RestyleGen, "restyle", packet, feedback, role="restyle")


@dataclass(frozen=True)
class AuthorRound:
    round_index: int
    candidate: Any
    issues: tuple[FeedbackIssue, ...]
    status: str
    regressed: tuple[FeedbackIssue, ...] = ()
    fixed: tuple[FeedbackIssue, ...] = ()
    reason: str = ""


@dataclass(frozen=True)
class AuthorRepairFeedback(Sequence[FeedbackIssue]):


    unresolved: tuple[FeedbackIssue, ...] = ()
    base: Any = None
    preserve: tuple[FeedbackIssue, ...] = ()
    fixed: tuple[tuple[FeedbackIssue, ...], ...] = ()
    rejected: tuple[tuple[FeedbackIssue, ...], ...] = ()
    history: tuple[AuthorRound, ...] = ()

    def __len__(self):
        return len(self.unresolved)

    def __getitem__(self, index):
        return self.unresolved[index]


class AuthorState(TypedDict, total=False):
    round: int
    feedback: AuthorRepairFeedback
    out: Any
    issues: list[FeedbackIssue]
    status: str | None
    best: Any
    best_issues: tuple[FeedbackIssue, ...]
    known_fixed: tuple[FeedbackIssue, ...]
    history: tuple[AuthorRound, ...]
    stop_reason: str
    writer_failed: bool


@dataclass(frozen=True)
class AuthorResult:
    ok: bool
    out: Any
    issues: tuple[FeedbackIssue, ...]
    rounds: int
    history: tuple[AuthorRound, ...] = ()
    stop_reason: str = ""


Write = Callable[[Sequence[FeedbackIssue]], Awaitable[Any]]
Check = Callable[[Any], "list[FeedbackIssue] | Awaitable[list[FeedbackIssue]]"]


def _issue_key(issue: FeedbackIssue):
    return issue.code, issue.where


async def run_author(
    write: Write,
    check: Check,
    *,
    max_rounds: int = 3,
    record: Callable[[AuthorRound], None] | None = None,
    seed: AuthorRepairFeedback | None = None,
) -> AuthorResult:

    graph = build_author_graph(write, check, max_rounds=max_rounds, record=record)
    state = await graph.ainvoke(
        {
            "round": 0,
            "feedback": seed or AuthorRepairFeedback(),
            "out": None,
            "issues": [],
            "status": None,
            **({"history": tuple(seed.history)} if seed is not None else {}),
        },
        config={"recursion_limit": 4 * max_rounds + 4},
    )
    return AuthorResult(
        ok=state["status"] == "done",
        out=state.get("best"),
        issues=state.get("best_issues", ())
        if state.get("best") is not None
        else tuple(state["issues"]),
        rounds=state["round"],
        history=state["history"],
        stop_reason=state["stop_reason"],
    )
