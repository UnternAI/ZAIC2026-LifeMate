from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import inspect
import sys
import threading
from types import ModuleType
from uuid import uuid4

from .lineage import SplitManifest
from .models import canonical_bytes, canonical_hash
from .train_asr import OfficialTrainSnapshot


@dataclass(frozen=True)
class _RuntimePin:
    source_hashes: tuple[tuple[str, str], ...]

    @property
    def identity(self):
        return canonical_hash(dict(self.source_hashes))


@dataclass(frozen=True)
class ExpectedTrainCapture:

    source_id: str
    environment_id: str
    producer_identity: str
    runtime_identity: str
    exclusions_hash: str
    data_root_identity: str
    snapshot_sha256: str
    state_sha256: str
    api_receipt_sha256: str
