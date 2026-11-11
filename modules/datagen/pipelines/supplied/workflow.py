from __future__ import annotations
import asyncio
from dataclasses import dataclass
from types import MappingProxyType
from workflows import Workflow
from workflows import step
from workflows.events import StartEvent
from workflows.events import StopEvent
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.jobs import JobRunPlan
from modules.datagen.contracts.jobs import JobPacket
from modules.datagen.contracts.jobs import JobCandidateRecord
from modules.datagen.contracts.job_runtime import CandidateDispositionRecord
from modules.datagen.contracts.job_runtime import JobDispatchResult
from modules.datagen.contracts.job_runtime import CandidateCheck
from modules.datagen.graphs.jobs import JobRuntimePorts
from modules.datagen.graphs.jobs import build_job_graph
from modules.datagen.graphs.jobs import capture_is_authoritative
from modules.datagen.graphs.jobs import checker_input


class JobRunReport(Contract):
    run_id: str
    planned: int
    kept: int
    rejected: int
    blocked_infra: int
    unsent: int
    candidate_count: int
    scope: str = "candidate; not AES episode verification or SFT release"


@dataclass
class JobRuntimeComposition:
    plan: JobRunPlan
    ledger: object
    workflow: object
    clients: tuple = ()

    async def close(self):
        try:
            for client in self.clients:
                await client.close()
        finally:
            self.ledger.close()


class JobWorkflow(Workflow):
    def __init__(self, *, ledger, packets, ports: JobRuntimePorts, timeout=None):
        super().__init__(timeout=timeout)
        if not isinstance(ledger.plan, JobRunPlan):
            raise ValueError("job workflow requires job plan")
        self.ledger = ledger
        self.ports = ports
        self.packets = MappingProxyType(
            {
                key: JobPacket.model_validate_json(canonical_bytes(value))
                for key, value in packets.items()
            }
        )
        if set(self.packets) != set(ledger.plan.planned_slot_ids):
            raise ValueError("exact admitted packets required")
        for slot, packet in self.packets.items():
            if packet.job_id != slot or packet.job_type != ledger.plan.job_type:
                raise ValueError("job packet identity mismatch")
        if ledger.plan.policy.history_mode == "selected_prior_complete_action":
            previous_group = None
            previous_index = None
            finished = set()
            for slot in ledger.plan.planned_slot_ids:
                packet = self.packets[slot]
                if packet.chain_group_id is None or packet.step_index is None:
                    raise ValueError(
                        "serial history requires explicit chain group and step index"
                    )
                if packet.chain_group_id != previous_group:
                    if packet.chain_group_id in finished:
                        raise ValueError("chain groups must remain contiguous")
                    if previous_group is not None:
                        finished.add(previous_group)
                    if packet.step_index != 0:
                        raise ValueError("chain must begin with step zero")
                elif packet.step_index != previous_index + 1:
                    raise ValueError("chain step order must be contiguous")
                previous_group = packet.chain_group_id
                previous_index = packet.step_index
        self.graph = build_job_graph(ledger=ledger, ports=ports)
        self._active = False
        self._worker = None
        self._issued = {}
        ledger.materialize_policy = self.materialize_policy

    def _packet(self, record):
        packet = JobPacket.model_validate_json(
            self.ledger._read_hash(record.packet_hash)
        )
        original = self.packets[record.job_id]
        fixed = packet.model_copy(
            update={"history": original.history, "messages": original.messages}
        )
        if fixed != original:
            raise ValueError("candidate changed fixed admitted packet")
        if self.ledger.plan.policy.history_mode == "supplied" and packet != original:
            raise ValueError("candidate changed supplied history")

        def structural(messages):
            return tuple(
                {
                    key: value
                    for key, value in message.items()
                    if key != "reasoning_content"
                }
                for message in messages
            )

        if structural(packet.history) != structural(original.history) or structural(
            packet.messages
        ) != structural(original.messages):
            raise ValueError("candidate changed supplied actions, IDs or content")
        return packet

    def materialize_policy(self, record, ledger):
        if ledger is not self.ledger:
            return False
        try:
            if isinstance(record, JobCandidateRecord):
                packet = self._packet(record)
                if (
                    record.conditioning != packet.conditioning
                    or record.conditioning_hash != packet.conditioning_hash
                    or record.checker_id != packet.checker_id
                    or record.checker_hash != packet.checker_hash
                    or record.source_manifest_hash != packet.source_manifest_hash
                    or record.arm_id != packet.arm_id
                ):
                    return False
                if (
                    not ledger.plan.policy.index_origin
                    <= record.draw_index
                    < ledger.plan.policy.index_origin + ledger.plan.policy.max_attempts
                ):
                    return False
                authorization = self._issued.get(canonical_hash(record))
                if authorization is None:
                    return False
                if authorization.input_hash != record.checker_input_hash:
                    return False
                if authorization.evidence_refs != record.checker_evidence_refs[:-1]:
                    return False
                retained = CandidateCheck.model_validate_json(
                    ledger.read_artifact(record.checker_evidence_refs[-1])
                )
                if retained != authorization:
                    return False
                if record.disposition != "kept":
                    return True
                if authorization.status != "pass":
                    return False
                result = JobDispatchResult(
                    attempt_id=record.attempt_id,
                    dispatch_ids=record.dispatch_ids,
                    raw_response_refs=record.raw_response_refs,
                    parsed_output=record.parsed_output,
                    delivery="response_captured",
                )
                if not capture_is_authoritative(ledger, packet, result):
                    return False
                if (
                    canonical_hash(checker_input(packet, result))
                    != record.checker_input_hash
                ):
                    return False
                checker = self.ports.checkers.get(record.checker_id)


                if checker is None or checker.checker_hash != record.checker_hash:
                    return False
                raw = ledger._read_hash(record.checker_input_hash)
                if canonical_hash(raw) != record.checker_input_hash:
                    return False
                return bool(record.checker_evidence_refs)
            if isinstance(record, CandidateDispositionRecord):
                if record.disposition != "accepted":
                    return True
                rows = {
                    r.identity(): r
                    for r in ledger.records("job_candidate")
                    if r.job_id == record.slot_id
                }
                if set(rows) != set(record.candidate_ids):
                    return False
                values = tuple(rows.values())
                policy = ledger.plan.policy
                passed = [r.identity() for r in values if r.disposition == "kept"]
                selected = tuple(
                    passed[:1] if policy.selection == "first_passing" else passed
                )
                if record.selected_candidate_ids != selected:
                    return False
                if not policy.fixed_draws <= len(values) <= policy.max_attempts:
                    return False
                if not any(r.disposition == "kept" for r in values):
                    return False
                if any(r.disposition in {"blocked_infra", "unsent"} for r in values):
                    return False
                if sorted(r.draw_index for r in values) != list(
                    range(policy.index_origin, policy.index_origin + len(values))
                ):
                    return False
                return all(self.materialize_policy(r, ledger) for r in values)
        except (ValueError, KeyError, OSError, TypeError):
            return False
        return False

    async def run(self, plan):
        if self._active:
            raise ValueError("one active job controller required")
        if canonical_bytes(plan) != canonical_bytes(self.ledger.plan):
            raise ValueError("run differs from frozen plan")
        if plan.dry_run:
            raise ValueError("execution requires explicit admitted non-dry-run plan")
        self._active = True
        handler = None
        self.ledger.reconcile()
        try:
            handler = super().run()
            await handler
            self.ledger.reconcile(close_run=True)
            latest = self.ledger.latest_dispositions()
            return JobRunReport(
                run_id=plan.run_id,
                planned=len(plan.planned_slot_ids),
                kept=sum(r.disposition == "accepted" for r in latest.values()),
                **{
                    name: sum(r.disposition == name for r in latest.values())
                    for name in ("rejected", "blocked_infra", "unsent")
                },
                candidate_count=len(self.ledger.records("job_candidate")),
            )
        except BaseException:
            if handler is not None:
                try:
                    await handler.cancel_run()
                except (Exception, asyncio.CancelledError):
                    pass
            if self._worker is not None and self._worker is not asyncio.current_task():
                self._worker.cancel()
                await asyncio.gather(self._worker, return_exceptions=True)
            self.ledger.reconcile(close_run=True)
            raise
        finally:
            self._active = False

    def _retained_history(self, terminal):
        if terminal.disposition != "accepted" or not terminal.selected_candidate_ids:
            return ()
        rows = {r.identity(): r for r in self.ledger.records("job_candidate")}
        selected = rows.get(terminal.selected_candidate_ids[0])
        if (
            selected is None
            or selected.disposition != "kept"
            or not selected.checker_evidence_refs
        ):
            return ()
        try:
            check = CandidateCheck.model_validate_json(
                self.ledger.read_artifact(selected.checker_evidence_refs[-1])
            )
            if (
                check.status != "pass"
                or not check.full_action_match
                or check.input_hash != selected.checker_input_hash
            ):
                return ()
            parsed = selected.parsed_output
            if parsed is None or "tool_calls" not in parsed:
                return ()
            return (
                {
                    "role": "assistant",
                    "content": parsed.get("content"),
                    "reasoning_content": parsed.get("reasoning_content"),
                    "tool_calls": parsed["tool_calls"],
                },
            )
        except (ValueError, OSError):
            return ()

    @step
    async def execute(self, ev: StartEvent) -> StopEvent:
        self._worker = asyncio.current_task()
        prior = ()
        previous_group = None
        prefix_ready = True
        try:
            for slot in self.ledger.plan.planned_slot_ids:
                packet = self.packets[slot]
                chained = (
                    self.ledger.plan.policy.history_mode
                    == "selected_prior_complete_action"
                )
                if packet.chain_group_id != previous_group:
                    prior = ()
                    prefix_ready = True
                    previous_group = packet.chain_group_id
                terminal = self.ledger.latest_dispositions().get(slot)
                if terminal is not None:
                    if chained:
                        retained = self._retained_history(terminal)
                        prior = prior + retained
                        prefix_ready = bool(retained)
                    continue
                if chained and not prefix_ready:
                    record = CandidateDispositionRecord(
                        run_id=self.ledger.plan.run_id,
                        slot_id=slot,
                        recipe_hash=self.ledger.plan.recipe.digest(),
                        disposition="blocked_infra",
                        reason_codes=("matched_chain_prefix_unavailable",),
                        evidence_refs=(),
                    )
                    self.ledger.materialize(record)
                    continue
                state = await self.graph.ainvoke(
                    {
                        "packet": self.packets[slot],
                        "records": (),
                        "prior_history": prior,
                        "draw_index": self.ledger.plan.policy.index_origin,
                    },
                    config={
                        "recursion_limit": self.ledger.plan.policy.max_attempts * 3 + 2
                    },
                )
                candidates = state["records"]
                refs = []
                for candidate, check in zip(candidates, state["checks"], strict=True):
                    self._issued[canonical_hash(candidate)] = check
                    self.ledger.materialize(candidate)
                    refs.append(self.ledger.put_artifact(canonical_bytes(candidate)))
                if any(r.disposition == "blocked_infra" for r in candidates):
                    disposition = "blocked_infra"
                elif any(r.disposition == "unsent" for r in candidates):
                    disposition = "unsent"
                elif any(r.disposition == "kept" for r in candidates):
                    disposition = "accepted"
                else:
                    disposition = "rejected"
                passed = [r.identity() for r in candidates if r.disposition == "kept"]
                selected = tuple(
                    passed[:1]
                    if self.ledger.plan.policy.selection == "first_passing"
                    else passed
                )
                policy = self.ledger.put_artifact(
                    canonical_bytes(
                        {
                            "type": "candidate_selection",
                            "policy": self.ledger.plan.policy.model_dump(mode="json"),
                            "slot_id": slot,
                            "candidate_ids": [r.identity() for r in candidates],
                            "selected_candidate_ids": selected,
                        }
                    )
                )
                record = CandidateDispositionRecord(
                    run_id=self.ledger.plan.run_id,
                    slot_id=slot,
                    recipe_hash=self.ledger.plan.recipe.digest(),
                    disposition=disposition,
                    attempt_id=candidates[-1].attempt_id,
                    candidate_ids=tuple(r.identity() for r in candidates),
                    selected_candidate_ids=selected,
                    reason_codes=("candidate_" + disposition,),
                    evidence_refs=tuple(refs) + (policy,),
                )
                self.ledger.materialize(record)
                selected_history = state.get("next_history", ())
                prior = prior + selected_history if chained else ()
                prefix_ready = bool(selected_history) if chained else True
            return StopEvent(result=True)
        finally:
            self._worker = None
