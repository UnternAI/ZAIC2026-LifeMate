from __future__ import annotations
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable
from typing import Mapping
from typing import TypedDict
from langgraph.graph import StateGraph
from langgraph.graph import START
from langgraph.graph import END
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.jobs import JobPacket
from modules.datagen.contracts.jobs import JobCandidateRecord
from modules.datagen.contracts.job_runtime import CandidateCheck
from modules.datagen.contracts.job_runtime import JobDispatchResult


@dataclass(frozen=True)
class JobChecker:
    checker_hash: str
    check: Callable
    preflight: Callable | None = None


@dataclass(frozen=True)
class JobRuntimePorts:
    dispatch: Callable
    checkers: Mapping[str, JobChecker]

    def __post_init__(self):
        object.__setattr__(self, "checkers", MappingProxyType(dict(self.checkers)))


class JobState(TypedDict, total=False):
    packet: JobPacket
    draw_index: int
    records: tuple[JobCandidateRecord, ...]
    prior_history: tuple[dict, ...]
    next_history: tuple[dict, ...]
    checks: tuple[CandidateCheck, ...]
    check_ref: object
    stop: bool
    check: CandidateCheck
    result: JobDispatchResult


def checker_input(packet, result):

    return dict(
        packet_hash=packet.digest(),
        parsed_output=result.parsed_output,
        raw_response_refs=[
            ref.model_dump(mode="json") for ref in result.raw_response_refs
        ],
        dispatch_ids=result.dispatch_ids,
    )


def capture_is_authoritative(ledger, packet, result):

    if not result.dispatch_ids or result.delivery != "response_captured":
        return False
    captures = {r.dispatch.dispatch_id: r for r in ledger.records("agent_call")}
    dispatches = {r.dispatch_id: r for r in ledger.dispatches()}
    if len(set(result.dispatch_ids)) != len(result.dispatch_ids):
        return False
    refs = []
    for identity in result.dispatch_ids:
        record = captures.get(identity)
        receipt = dispatches.get(identity)
        if (
            record is None
            or receipt is None
            or record.dispatch != receipt
            or receipt.delivery != "response_captured"
            or receipt.attempt_id != result.attempt_id
            or receipt.request_hash != packet.digest()
            or record.raw_response not in result.raw_response_refs
            or record.usage is None
            or record.error is not None
            or canonical_bytes(record.parsed_output)
            != canonical_bytes(result.parsed_output)
        ):
            return False
        ledger.read_artifact(record.raw_response)
        refs.append(record.raw_response)
    return tuple(refs) == result.raw_response_refs


def build_job_graph(*, ledger, ports: JobRuntimePorts):
    policy = ledger.plan.policy

    async def dispatch(state):
        packet = state["packet"]
        draw = state.get("draw_index", policy.index_origin)


        if state.get("prior_history"):
            from modules.datagen.runtime.rendering.jobs import inject_selected_reasoning

            packet = inject_selected_reasoning(packet, state["prior_history"])
        ledger.put_artifact(packet.request_bytes())
        try:
            checker = ports.checkers.get(packet.checker_id)
            if checker is None or checker.checker_hash != packet.checker_hash:
                raise ValueError("trusted_checker_unavailable")
            if checker.preflight is not None:
                import inspect

                checked = checker.preflight(packet)
                if inspect.isawaitable(checked):
                    await checked
        except Exception as exc:
            return {
                "packet": packet,
                "draw_index": draw,
                "result": JobDispatchResult(
                    attempt_id=canonical_hash(
                        {"packet": packet.digest(), "draw": draw}
                    ),
                    dispatch_ids=(),
                    raw_response_refs=(),
                    parsed_output=None,
                    delivery="confirmed_not_sent",
                    reason_codes=("prompt_preflight_" + type(exc).__name__,),
                ),
            }
        try:
            result = await ports.dispatch(packet, draw)
            result = JobDispatchResult.model_validate_json(canonical_bytes(result))
        except Exception as exc:
            result = JobDispatchResult(
                attempt_id=canonical_hash({"packet": packet.digest(), "draw": draw}),
                dispatch_ids=(),
                raw_response_refs=(),
                parsed_output=None,
                delivery="unsent",
                reason_codes=("dispatch_" + type(exc).__name__,),
            )
        return {"packet": packet, "draw_index": draw, "result": result}

    async def check(state):
        packet = state["packet"]
        result = state["result"]
        payload = checker_input(packet, result)
        digest = canonical_hash(payload)
        ledger.put_artifact(canonical_bytes(payload))
        checker = ports.checkers.get(packet.checker_id)
        if not capture_is_authoritative(ledger, packet, result):
            verdict = CandidateCheck(
                status="unknown",
                input_hash=digest,
                evidence_refs=(),
                reason_codes=result.reason_codes
                or ("complete_authoritative_capture_missing",),
            )
        elif checker is None or checker.checker_hash != packet.checker_hash:
            verdict = CandidateCheck(
                status="unknown",
                input_hash=digest,
                evidence_refs=(),
                reason_codes=("trusted_checker_unavailable",),
            )
        else:
            try:
                value = checker.check(packet, result)
                import inspect

                if inspect.isawaitable(value):
                    value = await value
                verdict = CandidateCheck.model_validate_json(canonical_bytes(value))
                if verdict.input_hash != digest:
                    raise ValueError("checker input binding differs")
                for ref in verdict.evidence_refs:
                    ledger.read_artifact(ref)
            except Exception as exc:
                verdict = CandidateCheck(
                    status="unknown",
                    input_hash=digest,
                    evidence_refs=(),
                    reason_codes=("checker_" + type(exc).__name__,),
                )
        ref = ledger.put_artifact(canonical_bytes(verdict))
        return {"check": verdict, "check_ref": ref}

    def select(state):
        packet = state["packet"]
        result = state["result"]
        verdict = state["check"]
        disposition = {"pass": "kept", "fail": "rejected", "unknown": "blocked_infra"}[
            verdict.status
        ]
        if result.delivery == "unsent" and not ledger.has_slot_dispatches(
            packet.job_id
        ):
            disposition = "unsent"
        candidate = JobCandidateRecord(
            run_id=ledger.plan.run_id,
            job_id=packet.job_id,
            attempt_id=result.attempt_id,
            job_type=packet.job_type,
            arm_id=packet.arm_id,
            draw_index=state["draw_index"],
            disposition=disposition,
            conditioning=packet.conditioning,
            conditioning_hash=packet.conditioning_hash,
            recipe_hash=ledger.plan.recipe.digest(),
            packet_hash=packet.digest(),
            source_manifest_hash=packet.source_manifest_hash,
            checker_id=packet.checker_id,
            checker_hash=packet.checker_hash,
            checker_input_hash=verdict.input_hash,
            checker_evidence_refs=verdict.evidence_refs + (state["check_ref"],),
            raw_response_refs=result.raw_response_refs,
            dispatch_ids=result.dispatch_ids,
            parsed_output=result.parsed_output,
            reason_codes=verdict.reason_codes,
        )
        records = state.get("records", ()) + (candidate,)
        draws = len(records)
        stop = (
            draws >= policy.max_attempts
            or disposition in {"blocked_infra", "unsent"}
            or (
                draws >= policy.fixed_draws
                and (
                    policy.selection == "all"
                    or any(r.disposition == "kept" for r in records)
                )
            )
        )
        history = ()


        if (
            disposition == "kept"
            and verdict.full_action_match
            and result.parsed_output is not None
        ):
            parsed = result.parsed_output
            if "tool_calls" in parsed:
                history = (
                    {
                        "role": "assistant",
                        "content": parsed.get("content"),
                        "reasoning_content": parsed.get("reasoning_content"),
                        "tool_calls": parsed["tool_calls"],
                    },
                )
        if policy.selection == "first_passing" and state.get("next_history"):
            history = state["next_history"]
        return {
            "records": records,
            "checks": state.get("checks", ()) + (verdict,),
            "stop": stop,
            "next_history": history,
            "draw_index": state["draw_index"] + 1,
            "prior_history": (),
        }

    graph = StateGraph(JobState)
    graph.add_node("dispatch", dispatch)
    graph.add_node("check", check)
    graph.add_node("select", select)
    graph.add_edge(START, "dispatch")
    graph.add_edge("dispatch", "check")
    graph.add_edge("check", "select")
    graph.add_conditional_edges(
        "select",
        lambda state: "done" if state["stop"] else "again",
        {"done": END, "again": "dispatch"},
    )
    return graph.compile()
