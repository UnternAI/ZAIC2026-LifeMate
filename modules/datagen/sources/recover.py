from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

from modules.datagen.sources.base import C2_CASE_ID
from modules.datagen.sources.base import HARD
from modules.datagen.sources.base import PlanRow
from modules.datagen.sources.base import case_asr_gates
from modules.datagen.sources.base import derived_case
from modules.datagen.sources.base import ladder_from_cfg
from modules.datagen.sources.base import limit_ladder
from modules.datagen.sources.base import load_case
from modules.datagen.sources.base import load_packets
from modules.datagen.sources.base import plan_row
from modules.datagen.sources.base import session_case
from modules.datagen.sources.base import train_samples
from modules.datagen.sources.train import pilot_subset
import modules.datagen.checks.episode.registry as registry
from modules.datagen.runtime.storage.episode_store.db import LedgerError
from modules.datagen.contracts.episodes.work import DEV_SYNTH
from modules.datagen.contracts.episodes.work import Behaviour
from modules.datagen.contracts.episodes.work import CaseSpec
from modules.datagen.contracts.episodes.work import Track

if TYPE_CHECKING:
    from modules.datagen.contracts.native import GateResult
    from modules.datagen.pipelines.native.runner import RunCtx
    from modules.datagen.agents.native.solver import Rung

PRE_BREAKS = ("wrong_action", "early_stop")


def packet_allowed(ctx: RunCtx, case_id: str) -> bool:

    if case_id in train_samples():
        return case_id in ctx.splits.allowed_ids
    m = C2_CASE_ID.fullmatch(case_id)
    if m is None:
        return False
    try:
        sha = ctx.ledger.slot_fields(m.group(1)).get("case_blobs", {}).get(case_id)
    except LedgerError:
        return False
    return sha is not None and DEV_SYNTH not in load_case(ctx.blobs, sha).tags


def prefix_modes(pk: dict, cfg: Any) -> list[tuple[str, int]]:

    c4, bp, out = cfg.cases.c4, pk["breakpoint"], []
    if "pre" in c4.modes and bp["type"] in PRE_BREAKS and bp["round"] > 0:
        out.append(("pre", int(bp["round"])))
    if "post" in c4.modes:
        m = next(
            (m for m in pk.get("mistakes", []) if m["type"] in c4.post_allowed), None
        )
        if m is not None and m["round"] + 1 < len(pk["rounds"]):
            out.append(("post", int(m["round"]) + 1))
    return out


class Recovery:
    kind = "c4"

    def __init__(self, cfg: Any, packets: str | Path | None = None):
        self.cfg = cfg
        path = packets or cfg.cases.c4.packets
        self.packets = load_packets(path) if path else []
        self._by_ref: dict[str, tuple[dict, int]] = {}
        self._prefix: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
        self._rejected: dict[str, dict] = {}
        for pk in self.packets:
            if pk["class"] != "ok":
                for mode, n in prefix_modes(pk, cfg):
                    self._by_ref[f"{pk['case_id']}|{pk['track']}|{mode}"] = (pk, n)

    def plan(self, ctx: RunCtx, pilot: int | None) -> list[PlanRow]:
        rows = [
            plan_row(ctx, "c4", pk["class"], ref, (pk["track"],))
            for ref, (pk, _) in sorted(self._by_ref.items())
            if packet_allowed(ctx, pk["case_id"])
        ]
        return pilot_subset(rows, pilot, ctx.recipe.digest(), "c4_pilot")


    def prefix_for(
        self, case: CaseSpec, track: Track
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        return self._prefix.get(case.case_id, ((), ()))

    def dpo_rejected(self, case: CaseSpec, track: Track) -> dict | None:

        return self._rejected.get(case.case_id)

    def ladder(self, case: CaseSpec, track: Track) -> tuple[Rung, ...]:
        return limit_ladder(
            ladder_from_cfg(self.cfg), self.cfg.cases.c4.k, hard=HARD in case.tags
        )

    def required_gates(self, case: CaseSpec, behaviour: Behaviour) -> tuple[str, ...]:
        return registry.required_for(case.kind, behaviour)

    def external_gates(
        self, case: CaseSpec, track: Track, ctx: RunCtx
    ) -> dict[str, GateResult]:
        return case_asr_gates(case, track, ctx.blobs)
