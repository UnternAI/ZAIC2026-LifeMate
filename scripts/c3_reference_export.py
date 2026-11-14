from __future__ import annotations

import argparse
import dataclasses
from collections import Counter
import json
from pathlib import Path

from modules.datagen.contracts.native import ArtifactRef, Contract, canonical_hash
from modules.datagen.runtime.paths import run_layout
from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
from modules.datagen.sft.episodes import sql, write_jsonl, write_text
from modules.datagen.sft.episodes.c3_compatibility import partition_catalogs
from modules.datagen.sft.episodes.c3_reference import compare_attempt
from modules.datagen.sft.episodes.split import _Split, _add_renamed_case
from modules.datagen.sources.base import load_case, train_samples
from modules.datagen.sft.episodes.renamed import source_ordered_public
from modules.datagen.sources.curriculum.splits import read_id_list
from modules.datagen.sources.synthetic.c3_selection import (
    load_train_catalog,
    protected_ids,
)
from modules.datagen.world.rename import RenameMap


def missing_attempt_disposition(disposition):

    return {
        "rejected": "rejected", "unsent": "unsent",
        "blocked_infra": "blocked_infra",
    }.get(disposition, "unknown")


class SelectedAttempt(Contract):
    case_id: str
    run: str
    case_sha: str
    attempt_id: str


def load_selection(path):
    items = [SelectedAttempt.model_validate(r) for r in json.loads(path.read_text())]
    if not items or len(items) != len({r.case_id for r in items}):
        raise ValueError("selection must contain unique nonempty case identities")
    return {r.case_id: r for r in items}


if __name__ == "__main__":
    raise SystemExit(main())
