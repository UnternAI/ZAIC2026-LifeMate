from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import modules.datagen.runtime.identity as ids
from modules.datagen.sources.base import HARD
from modules.datagen.sources.base import K_TAG
from modules.datagen.sources.base import PlanRow
from modules.datagen.sources.base import Rejection
from modules.datagen.sources.base import behaviour_of
from modules.datagen.sources.base import case_asr_gates
from modules.datagen.sources.base import ladder_from_cfg
from modules.datagen.sources.base import limit_ladder
from modules.datagen.sources.base import plan_row
from modules.datagen.sources.base import tag_k
from modules.datagen.sources.base import tool_kinds
from modules.datagen.sources.base import train_case
from modules.datagen.sources.base import train_samples
from modules.datagen.sources.base import with_speech
import modules.datagen.checks.episode.registry as registry
from modules.datagen.runtime.paths import REPO
from modules.datagen.contracts.episodes.work import Behaviour
from modules.datagen.contracts.episodes.work import CaseSpec
from modules.datagen.contracts.episodes.work import Track

if TYPE_CHECKING:
    from modules.datagen.contracts.native import GateResult
    from modules.datagen.pipelines.native.runner import RunCtx
    from modules.datagen.agents.native.solver import Rung


def load_hardness(path: str | Path) -> dict[str, bool]:

    p = Path(path) if Path(path).is_absolute() else REPO / path
    out: dict[str, bool] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pk = json.loads(line)
            out[pk["case_id"]] = out.get(pk["case_id"], False) or float(pk["lb"]) < 1.0
    return out


def tracks_for(cfg: Any, ctx: RunCtx, sample: dict) -> tuple[Track, ...]:
    cache = ctx.asr.get("cache")
    return tuple(
        t
        for t in cfg.cases.c1.tracks
        if t == "text" or (cache is not None and has_blocks(cache, sample))
    )


def pilot_subset(
    rows: list[PlanRow], pilot: int | None, digest: str, purpose: str
) -> list[PlanRow]:

    if pilot is None or pilot >= len(rows):
        return rows
    keep = set(ids.rng_for(digest, purpose).permutation(len(rows))[:pilot].tolist())
    return [r for i, r in enumerate(rows) if i in keep]


class TrainDistill:
    kind = "c1"

    def __init__(self, cfg: Any, *, hardness: dict[str, bool] | None = None):
        self.cfg = cfg
        c1 = cfg.cases.c1
        self.hardness = (
            hardness
            if hardness is not None
            else (load_hardness(c1.student_hardness) if c1.student_hardness else None)
        )

    def _tags(self, sid: str) -> set[str]:
        c1 = self.cfg.cases.c1
        if self.hardness is None:
            return {f"{K_TAG}{c1.k_default}"}
        failed = self.hardness.get(sid)
        if failed is None:
            return {f"{K_TAG}{c1.k_default}"}
        return {f"{K_TAG}{c1.k_fail}", HARD} if failed else {f"{K_TAG}{c1.k_pass}"}

    def plan(self, ctx: RunCtx, pilot: int | None) -> list[PlanRow]:
        samples = train_samples()
        kinds = tool_kinds(ctx.rt.catalog)
        rows = []
        for sid in sorted(ctx.splits.allowed_ids):
            s = samples[sid]
            prio = 1 if HARD in self._tags(sid) else 0
            beh = behaviour_of(s["label"]["tool_calls"], kinds)
            rows.append(
                plan_row(ctx, "c1", beh, sid, tracks_for(self.cfg, ctx, s), prio)
            )
        return pilot_subset(rows, pilot, ctx.recipe.digest(), "c1_pilot")

    async def author(self, slot: PlanRow, ctx: RunCtx) -> list[CaseSpec] | Rejection:
        sample = train_samples()[slot.source_ref]
        case = train_case(
            sample,
            ctx.rt,
            "c1",
            drop_apps=ctx.splits.excluded_apps,
            tags=self._tags(slot.source_ref),
        )
        if case.gold.behaviour == "ask" and case.gold.ask_target is None:
            return Rejection(("gold_ask_not_single_param",))
        if "asr" in slot.tracks:
            case = dataclasses.replace(
                case, public=with_speech(case.public, ctx.asr["cache"], slot.seed)
            )
        return [case]

    def ladder(self, case: CaseSpec, track: Track) -> tuple[Rung, ...]:
        k = tag_k(case.tags, self.cfg.cases.c1.k_default)
        return limit_ladder(ladder_from_cfg(self.cfg), k, hard=HARD in case.tags)

    def required_gates(self, case: CaseSpec, behaviour: Behaviour) -> tuple[str, ...]:
        return registry.required_for(case.kind, behaviour)

    def external_gates(
        self, case: CaseSpec, track: Track, ctx: RunCtx
    ) -> dict[str, GateResult]:
        return case_asr_gates(case, track, ctx.blobs)
