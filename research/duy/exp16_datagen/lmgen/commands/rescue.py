from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lmgen.commands import add_config_arg, config_from_args, user_path

if TYPE_CHECKING:
    from lmgen.cases.base import PlanRow
    from lmgen.contracts import GateResult
    from lmgen.orchestrate.runner import RunCtx
    from lmgen.roles.solver import Rung
    from lmgen.schemas.work import Behaviour, CaseSpec, Track

PRIORITY = 1000
RESCUE = "rescue"


def top_rung_ladder(cfg: Any) -> tuple[Rung, ...]:

    from lmgen.cases.base import ladder_from_cfg

    ladder = ladder_from_cfg(cfg)
    return (*(dataclasses.replace(r, k=0) for r in ladder[:-1]), dataclasses.replace(ladder[-1], cells="all"))


class Rescue:


    def __init__(self, kind: str, cfg: Any, lines: list[dict]):
        self.kind, self.cfg = kind, cfg
        self.lines = [x for x in lines if x["kind"] == kind]

    def plan(self, ctx: RunCtx, pilot: int | None) -> list[PlanRow]:
        from lmgen.cases.base import load_case, plan_row
        from lmgen.schemas.work import DEV_SYNTH

        rows = {f"{RESCUE}|{x['case_sha']}|{x['track']}": x for x in self.lines
                if DEV_SYNTH not in load_case(ctx.blobs, x["case_sha"]).tags}
        out = [plan_row(ctx, self.kind, RESCUE, ref, (x["track"],), PRIORITY) for ref, x in sorted(rows.items())]
        return out if pilot is None else out[:pilot]

    async def author(self, slot: PlanRow, ctx: RunCtx) -> list[CaseSpec]:
        from lmgen.cases.base import HARD, derived_case, load_case, put_case
        from lmgen.cases.c2_synth import register_apps
        from lmgen.orchestrate.ladder import RESCUE_TAG

        sha = slot.source_ref.split("|")[1]
        case = load_case(ctx.blobs, sha)
        register_apps(ctx, case.env.installed)
        new = derived_case(case, case.kind, RESCUE, tags={HARD, RESCUE_TAG})
        ctx.ledger.set_slot(slot.plan_id, "authoring", case_blobs={new.case_id: put_case(ctx.blobs, new)})
        return [new]

    def ladder(self, case: CaseSpec, track: Track) -> tuple[Rung, ...]:
        return top_rung_ladder(self.cfg)

    def required_gates(self, case: CaseSpec, behaviour: Behaviour) -> tuple[str, ...]:
        from lmgen.gates import registry

        return registry.required_for(case.kind, behaviour)

    def external_gates(self, case: CaseSpec, track: Track, ctx: RunCtx) -> dict[str, GateResult]:
        from lmgen.cases.base import case_asr_gates

        return case_asr_gates(case, track, ctx.blobs)


async def rescue_all(ctx: RunCtx, lines: list[dict], max_usd: Decimal | None) -> list[dict]:
    from lmgen.orchestrate.runner import run_case

    outs = []
    for kind in KINDS:
        src = Rescue(kind, ctx.cfg, lines)
        rows = src.plan(ctx, None)
        if not rows:
            continue
        ctx.ledger.plan(rows)
        still_open = {r.plan_id for r in ctx.ledger.next_slots(kind, len(rows))} & {r.plan_id for r in rows}
        outs.append(await run_case(ctx, src, pilot=len(still_open), max_usd=max_usd))
        if ctx.halt.is_set():
            break
    return outs
