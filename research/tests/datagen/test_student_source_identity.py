from contextlib import nullcontext
from types import SimpleNamespace
import asyncio

import pytest

from modules.datagen.contracts.episodes.work import Rollout
from modules.datagen.runtime import identity
from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
from modules.datagen.sources import rewards


class JournalFixture:
    def __init__(self):
        self.bindings, self.attempts, self.gates, self.fields = {}, {}, {}, {}

    def bind_attempt(self, aid, slot):
        assert self.bindings.setdefault(aid, slot) == slot

    def attempts_for(self, slot):
        return [row for row in self.attempts.values() if row["plan_id"] == slot]

    def slot_fields(self, slot):
        return dict(self.fields.get(slot, {}))

    def set_slot(self, slot, _state, **fields):
        self.fields.setdefault(slot, {}).update(fields)

    def transaction(self):
        return nullcontext()

    def record_attempt(self, ref, row):
        assert row.attempt_id not in self.attempts
        assert self.bindings[row.attempt_id] == row.plan_id
        self.attempts[row.attempt_id] = {**row.model_dump(), "rollout_sha": ref.sha256}

    def record_gates(self, aid, gates):
        self.gates[aid] = tuple(gates)

    def gates_for(self, aid):
        return self.gates[aid]
