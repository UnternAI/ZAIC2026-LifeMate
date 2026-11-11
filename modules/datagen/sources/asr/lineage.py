from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from pathlib import PurePosixPath
import re
import zipfile

from modules.datagen.sources.asr.evidence import _digest


def _hash_file(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


@dataclass(frozen=True)
class FoldAssignment:
    fold_id: str
    train_ids: tuple[str, ...]
    decode_ids: tuple[str, ...]


@dataclass(frozen=True)
class CleanRebuildPlan:
    folds: tuple[FoldAssignment, ...]
    excluded_ids: tuple[str, ...]
    initialization_sha256: str | None
    tokenizer_assets: tuple[tuple[str, str], ...]
    decode_config_sha256: str | None
    max_steps: int
    wall_seconds: int
    blockers: tuple[str, ...]

    @property
    def ready(self):

        return False

    @property
    def training_eligible(self):
        return False


def plan_clean_folds(
    assignments,
    *,
    excluded,
    initialization_sha256,
    tokenizer_assets,
    decode_config_sha256,
    max_steps,
    wall_seconds,
):

    if (
        type(max_steps) is not int
        or type(wall_seconds) is not int
        or min(max_steps, wall_seconds) < 1
    ):
        raise ValueError(
            "positive explicit training step and wall-time caps are required"
        )
    excluded = frozenset(excluded)
    if any(
        group == "holdout_0" and sid not in excluded
        for sid, group in assignments.items()
    ):
        raise ValueError("holdout sessions must be explicitly excluded")
    permitted = {
        sid: group for sid, group in assignments.items() if sid not in excluded
    }
    if not permitted or any(
        re.fullmatch(r"fold\d+", group) is None for group in permitted.values()
    ):
        raise ValueError("permitted sessions require explicit fold assignments")
    folds = tuple(
        FoldAssignment(
            group,
            tuple(
                sorted(sid for sid, assigned in permitted.items() if assigned != group)
            ),
            tuple(
                sorted(sid for sid, assigned in permitted.items() if assigned == group)
            ),
        )
        for group in sorted(set(permitted.values()))
    )
    if any(not fold.train_ids or not fold.decode_ids for fold in folds):
        raise ValueError("each fold requires training and unseen decode sessions")
    for value in (initialization_sha256, decode_config_sha256):
        if value is not None:
            _digest(value)
    for _, sha in tokenizer_assets:
        _digest(sha)
    blockers = ["independent_source_license_and_lineage_approval_required"]
    if initialization_sha256 is None:
        blockers.append("clean_pretrained_initialization_missing")
    if not tokenizer_assets:
        blockers.append("native_tokenizer_assets_missing")
    if decode_config_sha256 is None:
        blockers.append("native_decode_config_missing")
    return CleanRebuildPlan(
        folds,
        tuple(sorted(excluded)),
        initialization_sha256,
        tuple(tokenizer_assets),
        decode_config_sha256,
        max_steps,
        wall_seconds,
        tuple(blockers),
    )
