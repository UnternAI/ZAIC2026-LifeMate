from __future__ import annotations

import asyncio
import fcntl
import json
import time
from collections import Counter
from pathlib import Path

from workflows import Workflow, Context, step
from workflows.events import Event, StartEvent, StopEvent

from modules.datagen.authored_flow.ledger import InfraError
from modules.datagen.authored_flow.ports import StationPorts
from modules.datagen.authored_flow.station import Family, FamilyCheckCoordinator
from modules.datagen.contracts.authored_flow import (
    Disposition, SlotState, SlotRecord, SlotJob, SealLine, digest,
)
from modules.datagen.graphs.authored_slot import build_authored_slot_graph


class PlanEvent(Event):
    family: str


class WriteEvent(Event):
    job: SlotJob


class ReviewEvent(Event):
    state: SlotState


class SealEvent(Event):
    family: str
    states: list[SlotState]


class FamilyDone(Event):
    family: str
    states: list[SlotState]
    finish_rc: int
    sealed: bool


class AuthoredFlowWorkflow(Workflow):
    def __init__(self, args, ledger, provider, *, family_factory=Family, ports_factory=StationPorts):
        super().__init__(timeout=None)
        self.args, self.ledger, self.provider = args, ledger, provider
        self.family_factory, self.ports_factory = family_factory, ports_factory
        self.families, self.jobs_by_family, self.coordinators = {}, {}, {}
        self.family_width = asyncio.Semaphore(args.families_at_once)
        self.slot_width = asyncio.Semaphore(args.width)
        self.started = time.time()

    @step
    async def start(self, ctx: Context, ev: StartEvent) -> PlanEvent | None:
        for name in self.args.families:
            ctx.send_event(PlanEvent(family=name))
        return None

    @step(num_workers=64)
    async def plan(self, ctx: Context, ev: PlanEvent) -> WriteEvent | SealEvent | None:
        await self.family_width.acquire()
        family = self.family_factory(self.args.root, ev.family, self.args, self.ledger)


        await asyncio.to_thread(self._setup_family, family)
        self.families[ev.family] = family
        self.coordinators[ev.family] = FamilyCheckCoordinator(family)
        jobs = family.jobs()
        self.jobs_by_family[ev.family] = jobs
        if not jobs:
            return SealEvent(family=ev.family, states=[])
        for job in jobs:
            ctx.send_event(WriteEvent(job=job))
        return None

    def _setup_family(self, family):
        from modules.datagen.authored_flow.ledger import Ledger
        local = Ledger(Path(self.args.out) / "ledger.sqlite")
        family.ledger = local
        try:
            family.setup()
        finally:
            local.close()
            family.ledger = self.ledger

    @step(num_workers=200)
    async def write(self, ev: WriteEvent) -> ReviewEvent:
        family = self.families[ev.job.family]
        if family.plan["slots"][ev.job.slot].get("skip"):
            return ReviewEvent(state=SlotState(job=ev.job, disposition=Disposition.skipped_by_plan, reason=str(family.plan["slots"][ev.job.slot].get("skip_reason") or "engine plan skip")))
        async with self.slot_width:
            ports = self.ports_factory(family, self.provider, self.coordinators[ev.job.family])
            graph = build_authored_slot_graph(ports, repair_rounds=self.args.repair_rounds, ledger=self.ledger)
            value = await graph.ainvoke(SlotState(job=ev.job), config={"recursion_limit":48})
            return ReviewEvent(state=SlotState.model_validate(value))

    @step(num_workers=64)
    async def review(self, ctx: Context, ev: ReviewEvent) -> SealEvent | None:
        family = ev.state.job.family
        events = ctx.collect_events(ev, [ReviewEvent]*len(self.jobs_by_family[family]), buffer_id=family)
        if events is None:
            return None
        return SealEvent(family=family, states=[e.state for e in events])

    @step(num_workers=6)
    async def seal(self, ev: SealEvent) -> FamilyDone:
        family = self.families[ev.family]
        states = sorted(ev.states, key=lambda s:s.job.slot)


        blocked = any(s.disposition in (Disposition.blocked_infra, Disposition.unsent) for s in states)
        rc, sealed = -1, False
        async with family.lock:
            family.guard()
            for state in states:
                if state.disposition == Disposition.dropped and state.job.slot in family.c.slots():
                    await asyncio.to_thread(family.c.drop, state.job.slot, "station left the slot out (api_author: " + state.reason[:200] + ")")
            if not blocked:
                rc = await asyncio.to_thread(family.finish)
                for index, state in enumerate(states):
                    if state.disposition == Disposition.approved and not family.c.has(state.job.slot):
                        states[index] = state.model_copy(update={"disposition":Disposition.dropped, "reason":"engine finish dropped slot after final family check"})
                if rc == 0 and not self.args.no_seal:
                    self._append_seal(family, states)
                    sealed = True
            for state in states:
                self.ledger.settle(SlotRecord(job=state.job, final_version=state.versions[-1] if state.versions else None,
                                              gates=state.gates, reviews=state.reviews, disposition=state.disposition, reason=state.reason))
        self.family_width.release()
        return FamilyDone(family=ev.family, states=states, finish_rc=rc, sealed=sealed)


    @step
    async def report(self, ctx: Context, ev: FamilyDone) -> StopEvent | None:
        events = ctx.collect_events(ev, [FamilyDone]*len(self.args.families))
        if events is None:
            return None
        result = batch_report(self.ledger, self.args.topup, time.time()-self.started)
        result["families_finish"] = {e.family:{"rc":e.finish_rc,"sealed":e.sealed} for e in events}
        path = Path(self.args.out) / "batch_report.json"
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return StopEvent(result=result)
