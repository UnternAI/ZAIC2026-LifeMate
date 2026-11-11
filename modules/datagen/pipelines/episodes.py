from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Literal
from workflows import Workflow
from workflows import Context
from workflows import step
from workflows.events import Event
from workflows.events import StartEvent
from workflows.events import StopEvent
from pydantic import Field
from modules.datagen.graphs.episode import GraphLimits
from modules.datagen.graphs.episode import GraphPorts
from modules.datagen.graphs.episode import build_author_graph
from modules.datagen.graphs.episode import build_solver_graph
from modules.datagen.checks.engine import episode_verified
from modules.datagen.checks.engine import REQUIRED_GATES
from modules.datagen.checks.engine import AuditReceipts
from modules.datagen.checks.engine import GateCriteria
from modules.datagen.checks.engine import GateSuite
from modules.datagen.checks.engine import strict_json
from modules.datagen.runtime.rendering.renderer import canonical_bytes
from modules.datagen.runtime.rendering.renderer import canonical_hash
from modules.datagen.runtime.rendering.renderer import RendererPin
from modules.datagen.runtime.rendering.renderer import prepare_history
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import Contract
from modules.datagen.contracts.core import DispositionRecord
from modules.datagen.contracts.core import ReleaseManifest
from modules.datagen.contracts.core import RunPlan
from modules.datagen.contracts.core import canonical_bytes as _unused_bytes
from modules.datagen.contracts.core import canonical_hash as _unused_hash

from modules.datagen.runtime.storage.ledger import (
    HistoricalEvidence as _HistoricalEvidence,
)


class SlotPlanned(Event):
    slot_id: str


class StageEvent(Event):
    slot_id: str
    state: dict = Field(default_factory=dict)


class Authored(StageEvent):
    pass


class Preflighted(StageEvent):
    pass


class Solved(StageEvent):
    pass


class Audited(StageEvent):
    pass


class FeedbackRouted(StageEvent):
    pass


class EpisodeVerified(StageEvent):
    pass


class DispositionWritten(Event):
    slot_id: str
    record: DispositionRecord


class SlotReport(Contract):
    slot_id: str
    disposition: Literal["accepted", "rejected", "blocked_infra", "unsent"]
    episode_verified: bool = False
    student_compatible: bool = False
    batch_selected: bool = False
    released: bool = False
    reason_codes: tuple[str, ...]
    compatibility_report_ref: ArtifactRef | None = None
    compatibility_reason_codes: tuple[str, ...] = ()


class RunReport(Contract):
    run_id: str
    planned: int
    accepted: int
    rejected: int
    blocked_infra: int
    unsent: int
    slots: tuple[SlotReport, ...]
    events: tuple[str, ...]
    evidence_refs: tuple[ArtifactRef, ...]


class GenerationWorkflow(Workflow):
    def __init__(
        self,
        *,
        ports: GraphPorts,
        limits: GraphLimits,
        cases,
        generate=False,
        renderer_pin=None,
        compatibility_runner=None,
        compatibility_mode_config=None,
        capture_verifier=None,
        timeout=None,
    ):
        super().__init__(timeout=timeout)
        self.ports = ports
        self.ledger = ports.ledger
        self.limits = limits
        self.cases = cases
        self.generate = generate
        self.compatibility_runner = compatibility_runner
        self.compatibility_mode_config = compatibility_mode_config
        self.capture_verifier = capture_verifier
        self.renderer_pin = renderer_pin or getattr(
            ports.runtime.observation_projector, "__self__", None
        )
        if not isinstance(self.renderer_pin, RendererPin):
            self.renderer_pin = None
        self.author_graph = build_author_graph(ports, limits)
        self.solver_graph = build_solver_graph(ports, limits)
        self._active = False
        self._records = {}
        self._events = []
        self._refs = []
        self._stage_refs = {}
        self._execution_workers = set()
        self._closing = False


        self.ledger.materialize_policy = self.materialize_policy

    @asynccontextmanager
    async def _execution_scope(self):


        if self._closing:
            raise asyncio.CancelledError()
        worker = asyncio.current_task()
        self._execution_workers.add(worker)
        try:
            yield
        finally:
            self._execution_workers.discard(worker)

    def _write_stage(self, cls, slot, state):
        if self._closing:
            raise asyncio.CancelledError()
        self._events.append(cls.__name__)

        case = state.get("case")
        attempt = state.get("attempt")
        payload = {
            "stage": cls.__name__,
            "slot_id": slot,
            "run_id": self.ledger.plan.run_id,
            "recipe_hash": self.ledger.plan.recipe.digest(),
            "case_hash": case.case_hash if case else None,
            "attempt_hash": canonical_hash(attempt) if attempt else None,
            "proposal": state.get("proposal"),
            "reason": state.get("reason"),
            "previous": self._stage_refs[slot][-1]
            if self._stage_refs.get(slot)
            else None,
        }
        ref = self.ledger.put_artifact(canonical_bytes(payload))
        self._refs.append(ref)
        self._stage_refs.setdefault(slot, []).append(ref)
        return cls(slot_id=slot, state=state)

    def _authoritative_verified(self, record):
        if not record.case_hash or not record.attempt_id:
            return False
        cases = [
            r.case
            for r in self.ledger.records("case")
            if r.case.case_hash == record.case_hash
        ]
        attempts = [
            r.attempt
            for r in self.ledger.records("attempt")
            if r.attempt.attempt_id == record.attempt_id
        ]
        if len(cases) != 1 or len(attempts) != 1:
            return False
        case, attempt = cases[0], attempts[0]
        from modules.datagen.contracts.feedback import require_current_pair

        require_current_pair(case, self.ledger)
        if (
            case.slot_id != record.slot_id
            or attempt.slot_id != record.slot_id
            or attempt.case_hash != case.case_hash
            or attempt.recipe_hash != record.recipe_hash
            or attempt.termination not in {"stop", "ask", "empty"}
        ):
            return False
        journals = self.ledger.attempt_checkpoints(attempt.attempt_id)
        if not journals or canonical_bytes(journals[-1].attempt) != canonical_bytes(
            attempt
        ):
            return False
        audits = [
            r
            for r in self.ledger.records("audit")
            if r.case_hash == case.case_hash
            and r.attempt_id == attempt.attempt_id
            and r.recipe_hash == record.recipe_hash
        ]
        if not audits:
            return False
        latest = audits[-1]
        if not latest.gates or not episode_verified(latest.gates, REQUIRED_GATES):
            return False

        for gate in latest.gates:
            for ref in gate.evidence_refs:
                self.ledger.read_artifact(ref)
        audit_ref = _HistoricalEvidence(self.ledger).put_artifact(
            canonical_bytes(latest)
        )
        if audit_ref not in record.evidence_refs:
            return False
        verification = []
        for ref in record.evidence_refs:
            try:
                payload = strict_json(self.ledger.read_artifact(ref))
            except ValueError:
                continue
            if (
                isinstance(payload, dict)
                and payload.get("type") == "l3_episode_verification"
            ):
                verification.append(payload)
        if len(verification) != 1:
            return False
        payload = verification[0]
        if (
            payload.get("case_hash") != case.case_hash
            or payload.get("attempt_hash") != canonical_hash(attempt)
            or payload.get("audit_run_id") != latest.audit_run_id
        ):
            return False
        criteria = GateCriteria.model_validate(payload["criteria"])
        self.ports.criteria_registry.select(case.catalog, criteria)
        audit = AuditReceipts.model_validate(payload["audit"])
        rebuilt = GateSuite(
            _HistoricalEvidence(self.ledger),
            proof_ports=self.ports.proof_ports,
            criteria_registry=self.ports.criteria_registry,
        ).evaluate(case, attempt, audit, criteria)
        return canonical_bytes(rebuilt) == canonical_bytes(
            latest.gates
        ) and episode_verified(rebuilt, REQUIRED_GATES)

    def materialize_policy(self, record, ledger):
        if ledger is not self.ledger or isinstance(record, ReleaseManifest):
            return False
        try:
            return record.disposition == "accepted" and self._authoritative_verified(
                record
            )
        except (ValueError, KeyError, TypeError, OSError):
            return False

    async def run(self, plan: RunPlan) -> RunReport:
        if self._active:
            raise ValueError("one active run per L3 controller")
        if canonical_bytes(plan) != canonical_bytes(self.ledger.plan):
            raise ValueError("run differs from authoritative frozen plan")
        self._active = True
        self._events = []
        self._refs = []
        self._stage_refs = {}
        self._execution_workers = set()
        self._closing = False
        self._dispatch_semaphore = asyncio.Semaphore(plan.concurrency)


        self.ledger.reconcile()
        self._records = dict(self.ledger.latest_dispositions())
        handler = None
        try:
            handler = super().run(plan=plan)
            await handler
            self.ledger.reconcile(close_run=True)
            return self._report()
        except BaseException:
            self._closing = True
            if handler is not None:
                try:
                    await handler.cancel_run()
                except (Exception, asyncio.CancelledError):
                    pass


            workers = tuple(self._execution_workers)
            for worker in workers:
                worker.cancel()
            if workers:
                await asyncio.gather(*workers, return_exceptions=True)
            self.ledger.reconcile(close_run=True)
            raise
        finally:
            self._active = False

    def _report(self):
        latest = self.ledger.latest_dispositions()
        slots = []
        for slot in self.ledger.plan.planned_slot_ids:
            record = latest[slot]
            compatibility_ref = None
            compatibility_reasons = ("student_compatibility_missing",)
            compatible = False
            for ref in record.evidence_refs:
                raw = self.ledger.read_artifact(ref)


                try:
                    payload = strict_json(raw)
                except ValueError:
                    continue
                if (
                    isinstance(payload, dict)
                    and payload.get("type") == "l3_student_compatibility"
                ):
                    compatibility_reasons = tuple(payload["reason_codes"])
                    if payload.get("report") is not None:
                        from modules.datagen.checks.student import CompatibilityReport

                        compatibility_ref = ArtifactRef.model_validate(
                            payload["report"]
                        )
                        report = CompatibilityReport.model_validate_json(
                            self.ledger.read_artifact(compatibility_ref)
                        )
                        compatible = report.student_compatible
            slots.append(
                SlotReport(
                    slot_id=slot,
                    disposition=record.disposition,
                    student_compatible=compatible,
                    compatibility_report_ref=compatibility_ref,
                    compatibility_reason_codes=compatibility_reasons,
                    episode_verified=record.disposition == "accepted"
                    and self.materialize_policy(record, self.ledger),
                    reason_codes=record.reason_codes,
                )
            )
        return RunReport(
            run_id=self.ledger.plan.run_id,
            planned=len(slots),
            slots=tuple(slots),
            **{
                name: sum(s.disposition == name for s in slots)
                for name in ("accepted", "rejected", "blocked_infra", "unsent")
            },
            events=tuple(self._events),
            evidence_refs=tuple(self._refs),
        )

    @step
    async def begin(self, ctx: Context, ev: StartEvent) -> SlotPlanned | StopEvent:
        pending = [
            slot
            for slot in self.ledger.plan.planned_slot_ids
            if slot not in self._records
        ]
        if not pending:
            return StopEvent(result=True)
        for slot in pending:
            ctx.send_event(SlotPlanned(slot_id=slot))
        return None

    @step(num_workers=2)
    async def author(self, ev: SlotPlanned) -> Authored:
        async with self._execution_scope():
            try:
                case = self.cases.get(ev.slot_id)
                if case is None:
                    return self._write_stage(
                        Authored,
                        ev.slot_id,
                        {
                            "proposal": "blocked_infra",
                            "reason": "case_preparation_authority_unavailable",
                        },
                    )
                if (
                    case.slot_id != ev.slot_id
                    or case.recipe_hash != self.ledger.plan.recipe.digest()
                ):
                    raise ValueError("planned case identity mismatch")
                if self.renderer_pin is None and any(
                    h.get("tool_results") for h in case.history
                ):
                    raise ValueError("retained history projector unavailable")
                if self.renderer_pin is not None:
                    case = prepare_history(case, self.renderer_pin)
                args = {"case": case, "generate": self.generate}
                if case.twin:
                    peers = [
                        c
                        for c in self.cases.values()
                        if c.slot_id != case.slot_id
                        and c.twin
                        and c.twin.pair_id == case.twin.pair_id
                    ]
                    if len(peers) == 1:
                        args["twin_peer"] = peers[0]
                async with self._dispatch_semaphore:
                    state = await self.author_graph.ainvoke(args)
            except Exception as exc:
                state = {
                    "proposal": "blocked_infra",
                    "reason": "author_entry_" + type(exc).__name__,
                }
            return self._write_stage(Authored, ev.slot_id, state)

    @step(num_workers=2)
    async def preflight(self, ev: Authored) -> Preflighted:
        state = ev.state
        if state.get("proposal") == "ready" and not state.get("preflight"):
            state = {
                **state,
                "proposal": "blocked_infra",
                "reason": "authoritative_preflight_missing",
            }
        return self._write_stage(Preflighted, ev.slot_id, state)

    @step(num_workers=2)
    async def solve(self, ev: Preflighted) -> Solved:
        async with self._execution_scope():
            state = ev.state
            if state.get("proposal") == "ready":
                try:
                    async with self._dispatch_semaphore:
                        state = await self.solver_graph.ainvoke(state)
                except Exception as exc:
                    state = {
                        **state,
                        "proposal": "blocked_infra",
                        "reason": "solver_entry_" + type(exc).__name__,
                    }
            state = {k: v for k, v in state.items() if k != "live"}
            return self._write_stage(Solved, ev.slot_id, state)

    @step(num_workers=2)
    async def audit(self, ev: Solved) -> Audited:
        state = ev.state
        if state.get("results"):
            authoritative = [
                r
                for r in self.ledger.records("audit")
                if r.audit_run_id == state.get("audit_run_id")
            ]
            if len(authoritative) != 1 or canonical_bytes(
                authoritative[0].gates
            ) != canonical_bytes(state["results"]):
                state = {
                    **state,
                    "proposal": "blocked_infra",
                    "reason": "authoritative_audit_missing",
                }
        return self._write_stage(Audited, ev.slot_id, state)

    @step(num_workers=2)
    async def feedback(self, ev: Audited) -> FeedbackRouted:
        return self._write_stage(FeedbackRouted, ev.slot_id, ev.state)

    @step(num_workers=2)
    async def verify(self, ev: FeedbackRouted) -> EpisodeVerified:
        state = ev.state
        state = {
            **state,
            "verified": bool(state.get("results"))
            and state.get("proposal") in {"episode_verified", "reserve"}
            and episode_verified(state["results"], REQUIRED_GATES),
        }
        return self._write_stage(EpisodeVerified, ev.slot_id, state)

    @step(num_workers=2)
    async def materialize(self, ev: EpisodeVerified) -> DispositionWritten:
        async with self._execution_scope():
            state = ev.state
            proposal = state.get("proposal", "blocked_infra")
            disposition = "blocked_infra"
            if state.get("verified"):
                disposition = "accepted"
            elif proposal == "unsent":
                disposition = "unsent"
            elif proposal in {"hard_backlog", "rejected", "needs_case_repair"}:
                disposition = "rejected"
            case = state.get("case")
            attempt = state.get("attempt")
            refs = list(self._stage_refs.get(ev.slot_id, ()))
            if state.get("verified"):
                audit = next(
                    r
                    for r in self.ledger.records("audit")
                    if r.audit_run_id == state["audit_run_id"]
                )
                refs.append(self.ledger.put_artifact(canonical_bytes(audit)))
                refs.append(
                    self.ledger.put_artifact(
                        canonical_bytes(
                            {
                                "type": "l3_episode_verification",
                                "case_hash": case.case_hash,
                                "attempt_hash": canonical_hash(attempt),
                                "audit_run_id": state["audit_run_id"],
                                "audit": state["audit"],
                                "criteria": state["criteria"],
                            }
                        )
                    )
                )
            record = DispositionRecord(
                run_id=self.ledger.plan.run_id,
                slot_id=ev.slot_id,
                recipe_hash=self.ledger.plan.recipe.digest(),
                disposition=disposition,
                case_hash=case.case_hash if case else None,
                attempt_id=attempt.attempt_id if attempt else None,
                reason_codes=(state.get("reason") or proposal,),
                evidence_refs=tuple(refs),
            )
            interrupted = None
            if disposition == "accepted":


                if not self.materialize_policy(record, self.ledger):
                    record = record.model_copy(
                        update={
                            "disposition": "blocked_infra",
                            "reason_codes": (
                                "authoritative_teacher_verification_failed",
                            ),
                        }
                    )
                else:
                    report_ref = None
                    binding_ref = None
                    reasons = ("student_compatibility_missing",)
                    try:
                        if (
                            self.renderer_pin is not None
                            and self.compatibility_mode_config is not None
                            and self.compatibility_runner is not None
                            and self.capture_verifier is not None
                        ):
                            from modules.datagen.runtime.rendering.renderer import (
                                render_attempt,
                            )
                            from modules.datagen.checks.student import bind_rows
                            from modules.datagen.checks.student import (
                                CompatibilityReport,
                            )

                            rows = render_attempt(attempt, self.renderer_pin)
                            binding = bind_rows(
                                rows,
                                self.renderer_pin,
                                **self.compatibility_mode_config.model_dump(),
                                capture_verifier=self.capture_verifier,
                            )
                            binding_ref = binding.evidence_ref
                            async with self._dispatch_semaphore:
                                report = await self.compatibility_runner(rows, binding)
                            report = CompatibilityReport.model_validate_json(
                                canonical_bytes(report)
                            )
                            if report.episode_hash != canonical_hash(
                                attempt
                            ) or report.binding_hash != canonical_hash(binding.data):
                                raise ValueError(
                                    "compatibility report differs from episode binding"
                                )
                            report_ref = self.ledger.put_artifact(
                                canonical_bytes(report)
                            )
                            reasons = report.reason_codes
                    except asyncio.CancelledError as exc:
                        interrupted = exc
                        reasons = ("student_capture_interrupted",)
                    except (ValueError, KeyError, OSError):
                        reasons = ("student_capture_missing_or_incomplete",)
                    evidence = self.ledger.put_artifact(
                        canonical_bytes(
                            {
                                "type": "l3_student_compatibility",
                                "attempt_id": attempt.attempt_id,
                                "episode_hash": canonical_hash(attempt),
                                "binding": binding_ref,
                                "report": report_ref,
                                "reason_codes": reasons,
                            }
                        )
                    )
                    self._refs.extend(
                        ref
                        for ref in (binding_ref, report_ref, evidence)
                        if ref is not None
                    )
                    record = record.model_copy(
                        update={"evidence_refs": record.evidence_refs + (evidence,)}
                    )
            self.ledger.materialize(record)
            if interrupted is not None:
                raise interrupted
            self._events.append("DispositionWritten")
            return DispositionWritten(slot_id=ev.slot_id, record=record)

    @step
    async def collect(self, ev: DispositionWritten) -> StopEvent | None:
        self._records[ev.slot_id] = ev.record
        if len(self._records) == len(self.ledger.plan.planned_slot_ids):
            return StopEvent(result=True)
        return None
