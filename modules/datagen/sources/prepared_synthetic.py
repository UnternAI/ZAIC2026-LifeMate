from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from types import MappingProxyType

from pydantic import Field

from modules.datagen.contracts.core import Contract, Digest
from modules.datagen.contracts.episodes.persist import PlanRowRecord
from modules.datagen.contracts.episodes.work import DEV_SYNTH
from modules.datagen.contracts.native import canonical_bytes
from modules.datagen.sources.base import (
    AuthorNotes,
    case_from_dict,
    limit_ladder,
    plan_row,
)
from modules.datagen.sources.synthetic.apps import SynthApps
from modules.datagen.world.appspec import AppSpec
from modules.datagen.world.compile import compile_app
from modules.datagen.world.state import WorldSpec


class PreparedAsset(Contract):
    path: str = Field(min_length=1)
    sha256: Digest
    bytes: int = Field(ge=0, le=MAX_ASSET_BYTES)


def _unique(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("duplicate prepared JSON key")
        out[key] = value
    return out


def _json(data):
    return json.loads(data, object_pairs_hook=_unique)


class PreparedSyntheticSource(SynthApps):


    @property
    def training_eligible(self):
        return False

    @property
    def release_status(self):
        return "unknown"

    @property
    def expected_keys(self):
        return frozenset((case_id, "text") for case_id in self._case_sha)

    def digest(self):
        return self.manifest_sha256

    def identity_manifest(self):
        return {
            "source": "prepared_synthetic",
            "manifest_sha256": self.digest(),
            "planned_slots": self.primary_slot_count,
            "case_blobs": dict(self._case_sha),
            "training_eligible": False,
            "release_status": "unknown",
        }

    def plan(self, ctx, pilot):
        if pilot not in (None, self.primary_slot_count):
            raise ValueError("partial pilot would change the prepared cohort")
        rows = [
            plan_row(ctx, self.kind, p.cell_key, p.source_ref, p.tracks, p.priority)
            for p in self._prepared_plans
        ]
        self._plans = {p.source_ref: p for p in rows}
        return rows

    async def author(self, slot, ctx):
        if self._plans.get(slot.source_ref) != slot:
            raise ValueError("prepared slot identity changed")
        family = slot.source_ref.split(".", 1)[0]
        cases = [
            case_from_dict(_json(self._blob(self._case_sha[cid])))
            for cid in self._groups[family]
        ]
        self._install_cases(ctx, cases)
        ctx.ledger.set_slot(
            slot.plan_id,
            "authoring",
            prepared_manifest=self.digest(),
            case_blobs={c.case_id: self._case_sha[c.case_id] for c in cases},
        )
        return cases

    def snapshot_cases(self):

        return tuple(
            case_from_dict(_json(self._blob(sha))) for sha in self._case_sha.values()
        )

    def install_assets(self, ctx):

        self._install_cases(ctx, self.snapshot_cases())


    def ladder(self, case, track):
        return limit_ladder(super().ladder(case, track), 1, hard="hard" in case.tags)
