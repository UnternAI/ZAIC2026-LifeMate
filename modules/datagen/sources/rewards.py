from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import modules.datagen.runtime.identity as ids
from modules.datagen.sources.base import C2_CASE_ID
from modules.datagen.sources.base import PlanRow
from modules.datagen.sources.base import behaviour_of
from modules.datagen.sources.base import case_asr_gates
from modules.datagen.sources.base import derived_case
from modules.datagen.sources.base import load_case
from modules.datagen.sources.base import load_packets
from modules.datagen.sources.base import plan_row
from modules.datagen.sources.base import session_case
from modules.datagen.sources.base import tool_kinds
from modules.datagen.sources.base import train_samples
from modules.datagen.sources.train import pilot_subset
from modules.datagen.sources.recover import packet_allowed
from modules.datagen.contracts.native import canonical_bytes
import modules.datagen.checks.episode.registry as registry
from modules.datagen.runtime.episode.adapter import render_spec
from modules.datagen.pipelines.native.ladder import load_rollout
from modules.datagen.graphs.native_episode import EpisodeIO
from modules.datagen.graphs.native_episode import run_episode
from modules.datagen.agents.native.solver import Rung
from modules.datagen.contracts.episodes.persist import AttemptRow
from modules.datagen.contracts.episodes.work import Behaviour
from modules.datagen.contracts.episodes.work import CaseSpec
from modules.datagen.contracts.episodes.work import Track

if TYPE_CHECKING:
    from modules.datagen.contracts.native import GateResult
    from modules.datagen.runtime.episode.adapter import RenderSpec
    from modules.datagen.runtime.episode.backends import Backend
    from modules.datagen.pipelines.native.runner import RunCtx

STUDENT = "student"
BackendFactory = Callable[["RenderSpec", int, float], "Backend"]


def sample_seed(case_id: str, k: int) -> int:
    return int(hashlib.sha256(f"{case_id}|{k}".encode()).hexdigest()[:8], 16)


def packet_behaviour(ctx: RunCtx, case_id: str) -> Behaviour:

    samples = train_samples()
    if case_id in samples:
        return behaviour_of(
            samples[case_id]["label"]["tool_calls"], tool_kinds(ctx.rt.catalog)
        )
    m = C2_CASE_ID.fullmatch(case_id)
    return load_case(
        ctx.blobs, ctx.ledger.slot_fields(m.group(1))["case_blobs"][case_id]
    ).gold.behaviour


def vllm_backend(
    cfg: Any, *, ctx=None, slot_id=None, attempt_id=None
) -> BackendFactory:

    from modules.datagen.runtime.episode.backends import StudentBackend


    return make


class StudentRFT:
    kind = "c5"

    def __init__(
        self,
        cfg: Any,
        packets: str | Path | None = None,
        *,
        backend: BackendFactory | None = None,
    ):
        self.cfg = cfg
        c5 = cfg.cases.c5
        items = load_packets(packets) if packets else []
        keep = [pk for pk in items if not c5.only_greedy_fail or float(pk["lb"]) < 1.0]
        self.items = {f"{pk['case_id']}|{pk['track']}": pk for pk in keep}
        self.backend = backend


    async def author(self, slot: PlanRow, ctx: RunCtx) -> list[CaseSpec]:
        pk = self.items[slot.source_ref]
        case = derived_case(session_case(ctx, pk["case_id"], pk["track"]), "c5", "c5")
        for track in slot.tracks:
            await self._sample(ctx, slot, case, track)
        return [case]


    def ladder(self, case: CaseSpec, track: Track) -> tuple[Rung, ...]:
        return (Rung(STUDENT, "low", self.cfg.cases.c5.k),)

    def required_gates(self, case: CaseSpec, behaviour: Behaviour) -> tuple[str, ...]:
        return registry.required_for(case.kind, behaviour)

    def external_gates(
        self, case: CaseSpec, track: Track, ctx: RunCtx
    ) -> dict[str, GateResult]:
        return case_asr_gates(case, track, ctx.blobs)
