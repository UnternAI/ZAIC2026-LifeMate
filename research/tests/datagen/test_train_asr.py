import copy
import unittest
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.runtime.rendering.visibility import project_solver
from modules.datagen.runtime.rendering.renderer import native_bytes


def official_binding(store, source_id, world=None):
    from modules.datagen.sources.asr.train import capture_official_train_state

    return capture_official_train_state(
        store,
        source_id,
        FixtureOfficialOwner(store, source_id, {} if world is None else world),
    )


class TrainASRTests(unittest.TestCase):


    def test_raw_history_requires_actual_renderer_projection(self):
        raw = self.build()
        self.assertIsInstance(raw.history[1]["tool_results"][0], dict)
        with self.assertRaises(ValueError):
            project_solver(raw)
        prepared, store, pin, payloads = self.prepared(raw)
        self.assertIsInstance(prepared.history[1]["tool_results"][0], str)
        self.assertEqual(len(prepared.history_projection_refs), 1)


    def test_catalog_native_unallowed_reference_is_rejected(self):
        row, cache, cat = fixture()
        row["context"]["installed_apps"]["toy"]["tools"] = ["toy.list"]
        with self.assertRaises(ValueError):
            self.build(row, cache, cat)


    def test_missing_or_duplicate_cache_turn_blocks(self):
        row, cache, cat = fixture()
        for bad in (cache[:1], cache + [cache[0]]):
            with self.assertRaises(ValueError):
                self.build(row, bad, cat)


if __name__ == "__main__":
    unittest.main()
