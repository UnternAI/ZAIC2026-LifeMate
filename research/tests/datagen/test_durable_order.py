import copy
from dataclasses import replace
import json
from pathlib import Path
import unittest

import modules.datagen.runtime.rendering.renderer as render
import modules.datagen.sources.records as sources
import modules.datagen.sources.asr.train as train_asr
from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import CaseRecord
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from tests.datagen.test_gates import GateFixture
from tests.datagen.test_render_student import FixtureTokenizer
from tests.datagen.test_train_asr import fixture


def native(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False).encode()


class DurableOrderTests(unittest.TestCase):

    def persisted(self, case):
        self.db.record_evidence(CaseRecord(case=case))
        return self.db.records("case")[-1].case


    def test_nonempty_history_without_results_gets_order_proof(self):
        raw = self.case.model_copy(update={"history": self.case.history[:1]})
        prepared = render.prepare_history(raw, self.pin)
        self.assertEqual(len(prepared.history_projection_refs), 1)
        restored = self.persisted(prepared)
        self.assertEqual(
            native(render.verify_history(restored, self.pin)), native(raw.history)
        )


    def test_durable_source_render_archive_and_readonly_recovery(self):
        self._durable_source_render_archive_and_readonly_recovery()

    def test_no_result_history_survives_archive_and_missing_order_leaf_fails(self):
        self.case = self.case.model_copy(update={"history": self.case.history[:1]})
        self._durable_source_render_archive_and_readonly_recovery()
