from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
import inspect
import sys
import threading
from types import ModuleType
from typing import Literal
from uuid import uuid4

from .lineage import SplitManifest
from .models import CaseVersion, canonical_bytes, canonical_hash
from .runtime import Environment, SyntheticSessionFactory
from .train_asr import OfficialTrainSnapshot, OfficialTrainStateBinding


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


def _execution_identity(environment_id, purpose):
    if purpose not in ('solver', 'reference_evaluation'):
        raise ValueError('unsupported environment purpose')
    if type(environment_id) is not str or not environment_id:
        raise ValueError('nonempty logical environment identity required')


class OfficialTrainExecutionFactory:

    def __init__(self, *, runtime_module: ModuleType, runtime_pin, data_root: Path,
                 split: SplitManifest, bindings: tuple[OfficialTrainStateBinding, ...],
                 evidence_store):
        if type(split) is not SplitManifest:
            raise ValueError('frozen TRAIN source exclusions required')
        for source_id in split.allowed_ids:
            validate_train_source_id(source_id)
        split = SplitManifest.model_validate(split.model_dump(mode='python'))
        if (not isinstance(data_root, (str, Path)) or not str(data_root)
                or not Path(data_root).is_absolute()):
            raise ValueError('explicit absolute TRAIN data root required')
        if type(bindings) is not tuple:
            raise ValueError('frozen concrete TRAIN state bindings required')
        self._bindings = {}
        self._allowed = frozenset(split.allowed_ids) - frozenset(split.excluded_ids)
        self._runtime_module, self._runtime_pin = runtime_module, runtime_pin
        self._data_root = Path(data_root)
        self._evidence_store = evidence_store
        root_identity = canonical_hash(str(self._data_root))
        for binding in bindings:
            if type(binding) is not OfficialTrainStateBinding or type(binding.owner) is not OfficialTrainStateOwner:
                raise ValueError('concrete official TRAIN owner binding required')
            source_id = validate_train_source_id(binding.snapshot.source_id)
            owner = binding.owner
            if (source_id not in self._allowed or source_id in self._bindings
                    or owner._runtime_module is not runtime_module or owner._runtime_pin is not runtime_pin
                    or owner._root_identity != root_identity or owner._exclusions_hash != split.digest()):
                raise ValueError('official TRAIN capture scope differs')
            binding.verify(source_id, binding.snapshot_ref, evidence_store)
            self._bindings[source_id] = binding
        self._session_factory, self._session_type, self._state_hash = _checked_runtime(runtime_module, runtime_pin)
        self._attempted = set()
        self._sessions = []
        self._lock = threading.RLock()

    @classmethod
    def _for_testing(cls, *, session_factory, **configuration):

        factory = cls(**configuration)
        factory._session_factory = session_factory
        return factory


class SourceEnvironmentFactory:

    def __init__(self, *, train: OfficialTrainExecutionFactory | None,
                 invented: SyntheticSessionFactory):
        if ((train is not None and type(train) is not OfficialTrainExecutionFactory)
                or type(invented) is not SyntheticSessionFactory):
            raise ValueError('reviewed source environment factories required')
        self._train, self._invented = train, invented
        self._attempted = set()
        self._lock = threading.RLock()
