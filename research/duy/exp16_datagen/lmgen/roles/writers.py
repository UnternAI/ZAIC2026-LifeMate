from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ValidationError

from lmgen.contracts import Contract
from lmgen.harness.backends import send
from lmgen.plan.blueprint import FeedbackIssue
from lmgen.providers.base import ChatRequest
from lmgen.roles import load_prompt
from lmgen.schemas.gen import AppSpecGen, BlueprintGen, RequestGen, RestyleGen, WorldGen

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from lmgen.orchestrate.runner import RunCtx
    from lmgen.plan.blueprint import Blueprint
    from lmgen.plan.cells import Cell
    from lmgen.world.appspec import AppSpec, StyleKnobs
    from lmgen.world.rename import RenameMap
    from lmgen.world.state import WorldSpec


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

    def next_key(self) -> str:
        k = f"{self.key}/{self.sent}"
        self.sent += 1
        return k


def field_guide(model: type[BaseModel]) -> str:

    schema = json.dumps(model.model_json_schema(), indent=2)
    return f"Reply with one json object that follows this JSON schema:\n{schema}"


def feedback_text(feedback: Sequence[FeedbackIssue]) -> str:
    lines = [f"- {i.code}: {i.message}" + (f" (at {i.where})" if i.where else "") for i in feedback]
    head = "Your previous json object has these problems. Return a corrected, complete json object."
    return "\n".join([head, *lines])


def _apps_view(apps: Sequence[AppSpec]) -> list[dict]:
    return [{"catalog": a.catalog_entry(), "collections": [c.model_dump(mode="json") for c in a.collections],
             "tool_effects": {t.name: t.effect.model_dump(mode="json") for t in a.tools}}
            for a in apps]


async def restyle(entry: dict, rmap: RenameMap, ctx: WriterCtx, feedback: Sequence[FeedbackIssue] = ()) -> RestyleGen:

    packet = {"app": entry}
    return await ask_json(ctx, RestyleGen, "restyle", packet, feedback, role="restyle")


class AuthorState(TypedDict):
    round: int
    feedback: list[FeedbackIssue]
    out: Any
    issues: list[FeedbackIssue]
    status: str | None


@dataclass(frozen=True)
class AuthorResult:
    ok: bool
    out: Any
    issues: tuple[FeedbackIssue, ...]
    rounds: int


Write = Callable[[Sequence[FeedbackIssue]], Awaitable[Any]]
Check = Callable[[Any], "list[FeedbackIssue] | Awaitable[list[FeedbackIssue]]"]


def build_author_graph(write: Write, check: Check, *, max_rounds: int = 3) -> CompiledStateGraph:


    async def write_node(s: AuthorState) -> dict:
        try:
            return {"out": await write(s["feedback"]), "issues": []}
        except WriterError as e:
            return {"out": None, "issues": e.issues}

    async def check_node(s: AuthorState) -> dict:
        if s["out"] is None:
            return {}
        res = check(s["out"])
        return {"issues": list(await res if inspect.isawaitable(res) else res)}

    def route(s: AuthorState) -> str:
        if not s["issues"]:
            return "done"
        return "repair" if s["round"] < max_rounds else "give_up"

    async def repair(s: AuthorState) -> dict:
        return {"round": s["round"] + 1, "feedback": s["issues"]}

    async def done(s: AuthorState) -> dict:
        return {"status": "done"}

    async def give_up(s: AuthorState) -> dict:
        return {"status": "give_up"}

    g = StateGraph(AuthorState)
    for name, fn in (("write", write_node), ("check", check_node), ("repair", repair), ("done", done),
                     ("give_up", give_up)):
        g.add_node(name, fn)
    g.add_edge(START, "write")
    g.add_edge("write", "check")
    g.add_conditional_edges("check", route, ["done", "repair", "give_up"])
    g.add_edge("repair", "write")
    g.add_edge("done", END)
    g.add_edge("give_up", END)
    return g.compile()


async def run_author(write: Write, check: Check, *, max_rounds: int = 3) -> AuthorResult:

    graph = build_author_graph(write, check, max_rounds=max_rounds)
    s = await graph.ainvoke({"round": 0, "feedback": [], "out": None, "issues": [], "status": None},
                            config={"recursion_limit": 6 * (max_rounds + 2)})
    return AuthorResult(ok=s["status"] == "done", out=s["out"], issues=tuple(s["issues"]), rounds=s["round"])
