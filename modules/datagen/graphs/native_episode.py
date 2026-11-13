from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING
from typing import Callable
from typing import TypedDict

from langgraph.graph import END
from langgraph.graph import START
from langgraph.graph import StateGraph

from modules.datagen.contracts.native import GateResult
from modules.datagen.contracts.native import canonical_bytes
from modules.datagen.checks.episode import TurnCtx
from modules.datagen.checks.episode import make_result
from modules.datagen.runtime.episode.adapter import EpisodeHandle
from modules.datagen.runtime.episode.adapter import HarnessAgent
from modules.datagen.runtime.episode.adapter import PromptOverflow
from modules.datagen.runtime.episode.adapter import RenderSpec
from modules.datagen.runtime.episode.adapter import tool_map_from_catalog
from modules.datagen.runtime.episode.backends import Backend
from modules.datagen.runtime.episode.backends import Decision
from modules.datagen.runtime.episode.backends import PrefixMismatch
from modules.datagen.runtime.episode.backends import ReplayBackend
from modules.datagen.runtime.storage.episode_store.blobs import HashOnlyBlobs
from modules.datagen.runtime.storage.episode_store.db import LedgerError
from modules.datagen.runtime.providers.base import ProviderError
from modules.datagen.runtime.providers.codec import ToolNameCodec
from modules.datagen.contracts.episodes.work import LiveEnv
from modules.datagen.contracts.episodes.work import PublicSession
from modules.datagen.contracts.episodes.work import RoundCapture
from modules.datagen.contracts.episodes.work import Rollout
from modules.datagen.contracts.episodes.work import Turn

if TYPE_CHECKING:
    from langgraph.graph.state import CompiledStateGraph

    from modules.datagen.checks.episode import GateCtx
    from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
    from modules.datagen.runtime.storage.episode_store.db import Ledger

TurnGate = Callable[[TurnCtx, Decision], GateResult]
MAX_RESAMPLES = 2


class EpisodeState(TypedDict):
    round: int
    turns: list[Turn]
    captures: list[RoundCapture]
    resample: int
    pending: Decision | None
    reasons: list[str]
    terminal: str | None


@dataclass(frozen=True)
class EpisodeIO:


    ledger: Ledger
    blobs: BlobStore
    gctx: GateCtx | None = None
    turn_gates: tuple[TurnGate, ...] = ()

    soft_turn_gates: tuple[TurnGate, ...] = ()
    llm: object | None = (
        None
    )


def _decision_gate(name: str, issue: str) -> TurnGate:
    def gate(t: TurnCtx, d: Decision) -> GateResult:
        bad = issue in d.issues
        return make_result(
            t.gctx,
            name,
            "fail" if bad else "pass",
            [issue] if bad else [],
            {
                "round": t.capture.round,
                "prompt_sha1": t.capture.prompt_sha1,
                "issues": list(d.issues),
            },
            gate,
        )

    gate.__name__ = f"turn_{name.lower()}"
    return gate


turn_one_call = _decision_gate("ONE_CALL", "multi_call")
turn_json_args = _decision_gate(
    "JSON_ARGS", "bad_arguments"
)
DECISION_GATES: tuple[TurnGate, ...] = (turn_one_call, turn_json_args)


def record_decision(
    io: EpisodeIO, attempt_id: str, capture: RoundCapture, resample: int, d: Decision
) -> None:

    ref = io.blobs.put(
        canonical_bytes(
            {
                "attempt_id": attempt_id,
                "round": capture.round,
                "resample": resample,
                "prompt_sha1": capture.prompt_sha1,
                "decision": d,
            }
        ),
        "decision",
    )
    io.ledger.decision_recorded(attempt_id, capture.round, resample, ref)


def _turn(cap: RoundCapture, d: Decision, out, reasons: Sequence[str]) -> Turn:
    return Turn(
        round=cap.round,
        capture_sha1=cap.prompt_sha1,
        request_sha256=d.request_sha256,
        raw_message=d.raw_message,
        reasoning=d.reasoning,
        note=d.note,
        thinking_source=d.thinking_source,
        call=out.call,
        student_text=d.student_text,
        validate=out.validate,
        result=out.result,
        resample_reasons=tuple(reasons),
        served_model=d.served_model,
        usage=d.usage,
        finish_reason=d.finish_reason,
    )


def build_episode_graph(
    agent: HarnessAgent,
    handle: EpisodeHandle,
    backend: Backend,
    turn_gates: Sequence[TurnGate],
    *,
    io: EpisodeIO,
    attempt_id: str,
    tools: dict[str, dict],
    prefix: Backend | None = None,
    n_prefix: int = 0,
    max_resamples: int = MAX_RESAMPLES,
) -> CompiledStateGraph:

    gates = (*DECISION_GATES, *turn_gates)
    soft_gates = tuple(io.soft_turn_gates)

    turn_gctx = replace(io.gctx, blobs=HashOnlyBlobs()) if io.gctx is not None else None

    def backend_for(s: EpisodeState) -> Backend:
        return prefix if prefix is not None and s["round"] < n_prefix else backend

    async def capture(s: EpisodeState) -> dict:
        try:
            cap = agent.capture(handle)
        except PromptOverflow:
            return {"terminal": "length"}
        return {
            "captures": [*s["captures"], cap],
            "resample": 0,
            "reasons": [],
            "pending": None,
        }


    async def pregate(s: EpisodeState) -> dict:
        if not backend_for(s).turn_gated:
            return {}
        t = TurnCtx(
            gctx=turn_gctx, capture=s["captures"][-1], tools=tools, env=handle.env
        )
        results = [g(t, s["pending"]) for g in gates]
        fails = [
            f"{r.name}:{code}"
            for r in results
            if r.status != "pass"
            for code in r.reason_codes
        ]

        soft = (
            []
            if fails
            else [
                f"{r.name}:{code}"
                for r in (g(t, s["pending"]) for g in soft_gates)
                if r.status == "fail"
                for code in r.reason_codes
            ]
        )
        if not fails and not soft:
            return {}
        reasons = [*s["reasons"], *fails, *soft]
        if s["resample"] < max_resamples:
            return {"resample": s["resample"] + 1, "reasons": reasons, "pending": None}
        if not fails:
            return {"reasons": reasons}
        return {
            "reasons": reasons,
            "pending": None,
            "terminal": f"turn_gate:{fails[0]}",
        }

    async def record(s: EpisodeState) -> dict:
        record_decision(io, attempt_id, s["captures"][-1], s["resample"], s["pending"])
        return {}

    async def execute(s: EpisodeState) -> dict:
        cap, d = s["captures"][-1], s["pending"]
        out = agent.step(handle, d.student_text)
        return {
            "turns": [*s["turns"], _turn(cap, d, out, s["reasons"])],
            "round": s["round"] + 1,
            "pending": None,
            "terminal": handle.stopped if agent.done(handle) else None,
        }

    def after_capture(s: EpisodeState) -> str:
        return END if s["terminal"] else "decide"

    def after_decide(s: EpisodeState) -> str:
        return END if s["terminal"] else "pregate"

    def after_pregate(s: EpisodeState) -> str:
        if s["terminal"]:
            return END
        return "decide" if s["pending"] is None else "record"

    def after_execute(s: EpisodeState) -> str:
        return END if s["terminal"] else "capture"

    g = StateGraph(EpisodeState)
    for name, fn in (
        ("capture", capture),
        ("decide", decide),
        ("pregate", pregate),
        ("record", record),
        ("execute", execute),
    ):
        g.add_node(name, fn)
    g.add_edge(START, "capture")
    g.add_conditional_edges("capture", after_capture, ["decide", END])
    g.add_conditional_edges("decide", after_decide, ["pregate", END])
    g.add_conditional_edges("pregate", after_pregate, ["decide", "record", END])
    g.add_edge("record", "execute")
    g.add_conditional_edges("execute", after_execute, ["capture", END])
    return g.compile()
