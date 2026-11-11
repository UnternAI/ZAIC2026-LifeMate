from __future__ import annotations

import asyncio
from collections import Counter
import hashlib
import json
from pathlib import Path

from lmgen.commands.run import build_ctx
from lmgen.config import load_config
from lmgen.contracts import canonical_bytes
from lmgen.gates import registry
from lmgen.harness.adapter import tool_map_from_catalog
from lmgen.harness.backends import Halted, TeacherBackend
from lmgen.harness.loop import run_episode
from lmgen.ledger.db import BudgetExhausted
from lmgen.orchestrate.ladder import DEFERRED, SolveResult, gate_ctx, make_env, required_gates, solve_ctx
from lmgen.orchestrate.runner import halt_watch
from lmgen.orchestrate.workflow import Authored, Blocked, Preflighted, SlotPlanned, SlotWorkflow, Unit, Unsent
from lmgen.providers.base import ProviderError
from lmgen.schemas.persist import AttemptRow
from lmgen.schemas.work import ASK_TOOL
from workflows import Workflow, step
from workflows.events import StopEvent

from modules.datagen.completion_curriculum import TERMINAL_NOTE_INSTRUCTION
from modules.datagen.thinking.sources.targeted import TargetedRepairSource
from ..backend import build_thinking_backend
from ..agent import agent_for
from ..agent.base import VettingRejected
from ..evaluation import completion_ab
from ..model.verdict import PromptVariant, ThinkingTask

TUNED_ASSISTED = "tuned_assisted"


def eligible_units(prepared):
    dropped = prepared.dropped if isinstance(prepared, Preflighted) else prepared.units
    failed_tracks = {unit.track for unit in dropped}
    return (
        [unit for unit in prepared.units if unit.track not in failed_tracks],
        [reason for unit in dropped for reason in unit.reasons],
    )


def score_effect(case, calls, state, tools):
    def actions(trace):
        return [call for call in trace if call["name"] == ASK_TOOL
                or tools.get(call["name"], {}).get("kind") == "write"]

    actual, expected = actions(calls), actions(case.gold.calls)
    actual_writes = Counter(canonical_bytes(call) for call in actual if call["name"] != ASK_TOOL)
    expected_writes = Counter(canonical_bytes(call) for call in expected if call["name"] != ASK_TOOL)
    wrote = any(call["name"] != ASK_TOOL for call in actual)
    asked = any(call["name"] == ASK_TOOL for call in actual)
    return {
        "action_and_state": actual == expected and state == case.gold.final_hash,
        "state_match": state == case.gold.final_hash,
        "write_on_ask": case.gold.behaviour == "ask" and bool(actual_writes - expected_writes),
        "writes_during_ask": case.gold.behaviour == "ask" and wrote,
        "missing_or_wrong_ask": case.gold.behaviour == "ask" and actual != expected,
        "unnecessary_ask": case.gold.behaviour == "act" and asked,
        "action_calls": actual,
        "off_task_write": bool(actual_writes - expected_writes),
    }


def _completion_condition(ctx, case):
    notes = {} if case.author_sha is None else ctx.blobs.get_json(case.author_sha)
    return notes.get("completion_boundary", {}).get("condition", case.gold.behaviour)


def _measure_insight_requests(arms):
    return arms in (completion_ab.INSIGHT_ARMS, completion_ab.PROTOCOL_ARMS) or set(arms) == {
        completion_ab.FOLDED_TREATMENT, completion_ab.EXPERT_TREATMENT,
    }


class ThinkingPilotWorkflow(Workflow):


    def __init__(self, ctx, source, prepared=None, arms=ARMS):
        super().__init__(timeout=None)
        self.ctx = ctx
        self.source = source
        self.standard = SlotWorkflow(ctx, source)
        self.prepared = prepared
        self.arms = arms


async def frozen_preflight(ctx, source, slots):
    standard = SlotWorkflow(ctx, source)
    prepared = {}
    for slot in slots:
        authored = await standard.author(SlotPlanned(slot=slot))
        if not isinstance(authored, Authored):
            raise ValueError(f"paired slot could not be authored: {slot.source_ref}: {authored.reasons}")
        preflighted = await standard.preflight(authored)
        units, _ = eligible_units(preflighted)
        source.validate_preflight(slot, units)
        prepared[slot.plan_id] = (authored, preflighted)
    return prepared


async def run(ctx, source, slots, prepared, arms=ARMS):
    sem = asyncio.Semaphore(4)

    async def one(slot):
        async with sem:
            workflow = ThinkingPilotWorkflow(ctx, source, prepared.get(slot.plan_id), arms)
            return await workflow.run(start_event=SlotPlanned(slot=slot))

    watch = asyncio.create_task(halt_watch(ctx))
    try:
        return await asyncio.gather(*(one(slot) for slot in slots))
    finally:
        watch.cancel()
        await asyncio.gather(watch, return_exceptions=True)


def _comparison_footer(report):

    if "insights_ab" in report:
        comparisons = report["insights_ab"]
        complete = (set(comparisons) == {completion_ab.FOLDED_TREATMENT, completion_ab.EXPERT_TREATMENT}
                    and all(row["paired_units"] == row["planned_units"] for row in comparisons.values()))
        return comparisons, 0 if complete else 4
    paired = report.get("lookup_ab") or report.get("completion_ab")
    return (paired["summary"] if paired else report["summary"],
            int(bool(paired and paired["paired_units"] != paired["planned_units"])))


def main(argv=None):
    from ..cli import main as thinking_main

    return thinking_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
