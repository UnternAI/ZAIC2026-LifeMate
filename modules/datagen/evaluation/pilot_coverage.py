from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
import argparse
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, ValidationError, model_validator

from modules.datagen.contracts.core import Contract, Digest, Nonempty, canonical_hash
from modules.datagen.contracts.episodes.work import Behaviour, Track
from modules.datagen.evaluation.post_blind_review import EpisodeReview

Count = Annotated[int, Field(strict=True, ge=0)]
ErrorKind = Literal[
    "write_on_ask",
    "unnecessary_ask",
    "missing_or_wrong_ask",
    "off_task_write",
    "extra_reads",
    "extra_writes",
    "premature_stop",
    "lookup_events",
]


class PlannedUnit(Contract):


    unit_id: Nonempty
    track: Track
    behaviour: Behaviour
    pair_id: Nonempty | None = None


class PlannedSlot(Contract):
    slot_id: Nonempty
    app: Nonempty
    group: Nonempty
    units: tuple[PlannedUnit, ...] = Field(min_length=1)


class CoverageRecord(Contract):


    unit_id: Nonempty
    authoring: Literal["authored", "rejected", "blocked_infra", "unsent"]
    case_id: Nonempty | None = None
    case_sha256: Digest | None = None
    preflight: Literal["pass", "fail", "unknown"] | None = None
    blind: Literal["completed", "blocked_infra", "unsent"] | None = None
    attempt_id: Nonempty | None = None
    rollout_sha256: Digest | None = None
    terminal: Nonempty | None = None
    all_gates_pass: Annotated[bool, Field(strict=True)] | None = None
    action_and_state: Annotated[bool, Field(strict=True)] | None = None
    errors: dict[ErrorKind, Count] = Field(default_factory=dict)
    reason_codes: tuple[Nonempty, ...] = ()


class CoverageReport(Contract):
    summary: dict[str, Count]
    apps: dict[str, dict[str, Count]]
    groups: dict[str, dict[str, Count]]
    cells: tuple[dict, ...]
    units: tuple[dict, ...]
    pairs: tuple[dict, ...]
    review_only: Literal[True] = True
    training_ready: Literal[False] = False


class CoverageInput(Contract):


    schema_version: Literal["pilot_coverage_input.v1"]
    planned: tuple[PlannedSlot, ...]
    records: tuple[CoverageRecord, ...]
    reviews: tuple[EpisodeReview, ...] = ()


MAX_METADATA_BYTES = 16 * 1024 * 1024
