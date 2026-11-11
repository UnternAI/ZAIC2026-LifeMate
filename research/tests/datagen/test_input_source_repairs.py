import json
import unittest
from dataclasses import replace
from unittest.mock import patch
import modules.datagen.sources.asr.train as source
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.sources.records import SourceManifest
from modules.datagen.sources.records import SourceProofPort
from modules.datagen.runtime.storage.archive import RunArchive
import tests.datagen.test_train_asr as train_fixture
import tests.datagen.test_ledger as ledger_fixture
import tests.datagen.test_gates as gate_fixture
from tests.datagen.test_render_student import FixtureTokenizer


class SourceAuthorityTests(unittest.TestCase):
    def test_empty_draft_without_official_owner_is_unknown(self):
        fixture = train_fixture.TrainASRTests(methodName="runTest")
        db, pin, case, port = fixture.historical_source_fixture()
        self.addCleanup(fixture.doCleanups)
        port = replace(
            port, extractors=(source.TrainASRSourceExtractor(renderer_pin=pin),)
        )
        self.assertEqual(case.initial_world, {})
        self.assertEqual(port.verify(case, None, None, db).status, "unknown")

    def authority_fixture(self):
        fixture = train_fixture.TrainASRTests(methodName="runTest")
        db, pin, case, port = fixture.historical_source_fixture()
        self.addCleanup(fixture.doCleanups)
        return db, pin, case, port, port.extractors[0].official_states[0]


class SourceArchiveTests(unittest.TestCase):

    def test_typed_train_leaves_are_retained_and_missing_source_denies(self):
        db, bundle, entry, release, authority = self.materialized()
        archive = RunArchive(db.root)
        inventory = {r.sha256 for r in archive.artifact_inventory}
        for ref in (
            bundle.train_artifact,
            bundle.cache_artifact,
            bundle.catalog_artifact,
            bundle.original_sft_artifact,
        ):
            self.assertIn(ref.sha256, inventory)
        self.assertNotIn("e" * 64, inventory)
        path = db.artifact_path(bundle.train_artifact)
        path.unlink()
        with self.assertRaises((ValueError, OSError)):
            RunArchive(db.root).audit()
        self.assertFalse(path.exists())
