from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

from modules.datagen.pipelines.operations import config_from_args

if TYPE_CHECKING:
    from modules.datagen.sources.base import PlanRow
    from modules.datagen.contracts.native import GateResult
    from modules.datagen.pipelines.native.runner import RunCtx
    from modules.datagen.agents.native.solver import Rung
    from modules.datagen.contracts.episodes.work import Behaviour
    from modules.datagen.contracts.episodes.work import CaseSpec
    from modules.datagen.contracts.episodes.work import Track

PRIORITY = 1000
RESCUE = "rescue"


def top_rung_ladder(cfg: Any) -> tuple[Rung, ...]:

    from modules.datagen.sources.base import ladder_from_cfg

    ladder = ladder_from_cfg(cfg)
    return (
        *(dataclasses.replace(r, k=0) for r in ladder[:-1]),
        dataclasses.replace(ladder[-1], cells="all"),
    )


class Rescue:


    def __init__(self, kind: str, cfg: Any, lines: list[dict]):
        self.kind, self.cfg = kind, cfg
        self.lines = [x for x in lines if x["kind"] == kind]

    def plan(self, ctx: RunCtx, pilot: int | None) -> list[PlanRow]:
        from modules.datagen.sources.base import load_case
        from modules.datagen.sources.base import plan_row
        from modules.datagen.contracts.episodes.work import DEV_SYNTH

        rows = {
            f"{RESCUE}|{x['case_sha']}|{x['track']}": x
            for x in self.lines
            if DEV_SYNTH not in load_case(ctx.blobs, x["case_sha"]).tags
        }
        out = [
            plan_row(ctx, self.kind, RESCUE, ref, (x["track"],), PRIORITY)
            for ref, x in sorted(rows.items())
        ]
        return out if pilot is None else out[:pilot]

    async def author(self, slot: PlanRow, ctx: RunCtx) -> list[CaseSpec]:
        from modules.datagen.sources.base import HARD
        from modules.datagen.sources.base import derived_case
        from modules.datagen.sources.base import load_case
        from modules.datagen.sources.base import put_case
        from modules.datagen.sources.synthetic.apps import register_apps
        from modules.datagen.pipelines.native.ladder import RESCUE_TAG

        sha = slot.source_ref.split("|")[1]
        case = load_case(ctx.blobs, sha)
        register_apps(ctx, case.env.installed)
        new = derived_case(case, case.kind, RESCUE, tags={HARD, RESCUE_TAG})
        ctx.ledger.set_slot(
            slot.plan_id,
            "authoring",
            case_blobs={new.case_id: put_case(ctx.blobs, new)},
        )
        return [new]

    def ladder(self, case: CaseSpec, track: Track) -> tuple[Rung, ...]:
        return top_rung_ladder(self.cfg)

    def required_gates(self, case: CaseSpec, behaviour: Behaviour) -> tuple[str, ...]:
        import modules.datagen.checks.episode.registry as registry

        return registry.required_for(case.kind, behaviour)

    def external_gates(
        self, case: CaseSpec, track: Track, ctx: RunCtx
    ) -> dict[str, GateResult]:
        from modules.datagen.sources.base import case_asr_gates

        return case_asr_gates(case, track, ctx.blobs)
