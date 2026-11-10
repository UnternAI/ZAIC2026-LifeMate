from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from lmgen.cases.base import load_case
from lmgen.cases.c2_synth import register_apps
from lmgen.contracts import canonical_bytes
from lmgen.ledger.blobs import BlobStore
from lmgen.schemas.persist import PlanRowRecord
from lmgen.world.appspec import AppSpec

from modules.datagen.lmgen_curriculum import CurriculumSource
from modules.datagen.thinking.sources.targeted import TargetedRepairSource


@dataclass(frozen=True)
class SourcedCase:
    run_root: Path
    plan_id: str
    case_blobs: dict[str, str]
    track: str
    group: str
    assets_root: Path | None = None

    @classmethod
    def from_ids(cls, run_root, plan_id, case_ids, track, group, *, assets_root=None):
        rows = _read_slots(run_root, plan_id)
        if len(rows) != 1:
            raise ValueError(f"unknown completed challenge slot {plan_id}")
        refs = rows[0][1]["case_blobs"]
        if not case_ids or len(set(case_ids)) != len(case_ids) or any(cid not in refs for cid in case_ids):
            raise ValueError(f"invalid challenge case IDs for {plan_id}")
        return cls(Path(run_root), plan_id, {cid: refs[cid] for cid in case_ids}, track, group,
                   Path(assets_root) if assets_root is not None else None)


@dataclass(frozen=True)
class FrozenSlot:
    plan: PlanRowRecord
    case_blobs: dict[str, str]
    expected_keys: frozenset[tuple[str, str]]
    group: str
    run_root: Path
    condition: str = "prior_cohort"

    def validate_preflight(self, units):
        keys = [(unit.case.case_id, unit.track) for unit in units]
        actual = set(keys)
        if len(keys) != len(actual):
            raise ValueError(f"duplicate frozen preflight keys in {self.plan.plan_id}")
        if actual != self.expected_keys:
            raise ValueError(
                f"frozen preflight changed in {self.plan.plan_id}: "
                f"missing={sorted(self.expected_keys - actual)}, extra={sorted(actual - self.expected_keys)}"
            )


class FrozenThinkingCohort(TargetedRepairSource):


    def __init__(self, cfg, run_root, *, expected_units=20, additional_runs=(), additional_cases=()):
        super().__init__(cfg)
        self._slots = {}
        self._cases = {}
        self._apps = {}
        self._blobs = {}
        self._conditions = {}
        self._add_run(Path(run_root))
        if len(self.expected_keys) != expected_units:
            raise ValueError(f"expected {expected_units} primary frozen units, found {len(self.expected_keys)}")
        self.primary_keys = self.expected_keys
        self.primary_slot_count = len(self._slots)
        for root in additional_runs:
            self._add_run(Path(root))
        for addition in additional_cases:
            self._add_challenge(addition)

    @property
    def expected_keys(self):
        return frozenset(key for slot in self._slots.values() for key in slot.expected_keys)


    def _add_run(self, run_root):
        for plan, fields in _read_slots(run_root):
            summary = fields["diagnostic_summary"]
            baseline = [row for row in fields["diagnostic_rows"] if row["arm"] == "baseline"]
            keys = frozenset((row["case_id"], row["track"]) for row in baseline)
            if (len(keys) != len(baseline) or len(keys) != summary["eligible_units"]
                    or any(row.get("blocked_infra") for row in baseline)):
                raise ValueError(f"incomplete baseline coverage for frozen slot {plan.plan_id}")
            self._add_slot(FrozenSlot(plan, fields["case_blobs"], keys, summary["group"], run_root))

    def _add_challenge(self, addition):
        rows = _read_slots(addition.run_root, addition.plan_id)
        if len(rows) != 1:
            raise ValueError(f"unknown completed challenge slot {addition.plan_id}")
        plan, fields = rows[0]
        if (addition.track not in plan.tracks or not addition.case_blobs
                or any(fields["case_blobs"].get(cid) != sha for cid, sha in addition.case_blobs.items())):
            raise ValueError(f"challenge refs differ from frozen ledger in {plan.plan_id}")
        plan = plan.model_copy(update={"tracks": (addition.track,)})
        keys = frozenset((cid, addition.track) for cid in addition.case_blobs)
        self._add_slot(FrozenSlot(plan, addition.case_blobs, keys, addition.group,
                                  Path(addition.assets_root or addition.run_root), "historical_unsafe"))

    def _add_slot(self, slot):
        plan_id = slot.plan.plan_id
        if (plan_id in self._slots or self._cases.keys() & slot.case_blobs.keys()
                or slot.plan.case != self.kind or slot.group not in self.pair_types):
            raise ValueError(f"duplicate or unsupported frozen slot {plan_id}")
        if not slot.expected_keys <= {(cid, track) for cid in slot.case_blobs for track in slot.plan.tracks}:
            raise ValueError(f"unplanned frozen case or track in {plan_id}")
        store = BlobStore(slot.run_root / "blobs")
        for cid, sha in slot.case_blobs.items():
            self._collect_blob(store, sha, "case")
            case = load_case(store, sha)
            if (case.case_id != cid or case.public.case_id != cid or case.env.kind != "synth"
                    or case.lineage.source_ids or not case.author_sha or not case.env.world_sha):
                raise ValueError(f"invalid synthetic input {cid}")
            self._collect_blob(store, case.env.world_sha, "world")
            self._collect_blob(store, case.author_sha, "author_notes")
            for name in case.env.installed:
                if not re.fullmatch(r"[a-z][a-z0-9_]*", name):
                    raise ValueError(f"invalid frozen app id {name!r}")
                raw = (slot.run_root / "apps" / name / "appspec.json").read_bytes()
                if AppSpec.model_validate_json(raw).id != name:
                    raise ValueError(f"frozen app id does not match its spec: {name}")
                if name in self._apps and self._apps[name] != raw:
                    raise ValueError(f"conflicting frozen app specs for {name}")
                self._apps[name] = raw
            self._cases[cid] = case
            self._conditions[cid] = slot.condition
        self._slots[plan_id] = slot


    def plan(self, ctx, pilot):
        if pilot not in (None, self.primary_slot_count, len(self._slots)):
            raise ValueError("partial pilot would change the frozen cohort")
        return [slot.plan for slot in self._slots.values()]

    async def author(self, slot, ctx):
        frozen = self._slots[slot.plan_id]
        if slot != frozen.plan:
            raise ValueError(f"frozen slot plan changed for {slot.plan_id}")
        cases = [self._cases[cid] for cid in sorted(frozen.case_blobs)]
        for case in cases:
            for name in case.env.installed:
                path = ctx.run.apps / name / "appspec.json"
                raw = self._apps[name]
                if path.exists():
                    if path.read_bytes() != raw:
                        raise ValueError(f"destination app spec conflicts with frozen input: {name}")
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(raw)
                registered = ctx.rt.spec_of(name)
                if registered is not None and registered != AppSpec.model_validate_json(raw):
                    raise ValueError(f"registered app spec conflicts with frozen input: {name}")
            register_apps(ctx, case.env.installed)
            if ctx.rt.catalog_for(case.env.installed) != case.public.catalog:
                raise ValueError(f"runtime catalog differs from frozen case {case.case_id}")
            for sha in (frozen.case_blobs[case.case_id], case.env.world_sha, case.author_sha):
                data, kind = self._blobs[sha]
                if ctx.blobs.put(data, kind).sha256 != sha or ctx.blobs.get(sha) != data:
                    raise ValueError(f"frozen {kind} copy failed verification: {sha}")
        ctx.ledger.set_slot(slot.plan_id, "authoring", case_blobs=frozen.case_blobs,
                            frozen_keys=sorted(frozen.expected_keys), frozen_condition=frozen.condition)
        return cases

    def group_for(self, slot):
        return self._slots[slot.plan_id].group

    def condition_for(self, slot):
        return self._slots[slot.plan_id].condition

    def validate_preflight(self, slot, units):
        self._slots[slot.plan_id].validate_preflight(units)

    def external_gates(self, case, track, ctx):
        if self._conditions[case.case_id] == "historical_unsafe":
            return CurriculumSource.external_gates(self, case, track, ctx)
        return super().external_gates(case, track, ctx)
