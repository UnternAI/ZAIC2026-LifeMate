import json
from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import patch

try:
    from modules.datagen import official_train as official
except ImportError:
    official = None

import test_runtime
import zaic_tools as runtime_module
from modules.datagen.models import canonical_bytes, canonical_hash
from modules.datagen.train_asr import capture_official_train_state
from modules.datagen.lineage import freeze_sources
import test_train_asr as train_fixture


class OfficialTrainOwnerTests(unittest.TestCase):


    def capture(self, owner):
        return capture_official_train_state(self.db, self.source_id, owner)


    def test_existing_typed_train_case_denies_fresh_unbound_owner_before_open(self):
        from modules.datagen.models import CaseRecord
        owner=self.owner();self.capture(owner)
        self.db.record_evidence(CaseRecord(case=self.case))
        fresh=self.owner()
        with self.assertRaises(ValueError): fresh.get_snapshot(self.source_id,self.db)
        self.assertEqual(len(self.created),1)
        self.assertEqual(fresh.expected_captures,())

    def test_duplicate_capture_never_reopens(self):
        owner = self.owner()
        self.capture(owner)
        with self.assertRaises(ValueError): self.capture(owner)
        self.assertEqual(len(self.created), 1)

    def test_preexisting_and_mid_capture_action_calls_deny_without_retry(self):
        runtime = runtime_module
        for action_timing in ('before', 'during'):
            owner = self.owner()
            ...
            owner._session_factory = factory
            with self.assertRaises(ValueError): self.capture(owner)
            with self.assertRaises(ValueError): self.capture(owner)
            self.assertEqual(owner.expected_captures, ())


    def test_maintained_fingerprint_includes_concrete_owner(self):
        from modules.datagen.factory import STACK_MODULES
        self.assertIn('official_train.py',STACK_MODULES)


class OfficialTrainExecutionTests(unittest.TestCase):
    setUp = OfficialTrainOwnerTests.setUp
    owner = OfficialTrainOwnerTests.owner
    capture = OfficialTrainOwnerTests.capture
