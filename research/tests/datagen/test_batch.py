from decimal import Decimal
from pathlib import Path
import tempfile
import unittest
from modules.datagen.contracts.core import DispositionRecord
from modules.datagen.contracts.core import canonical_hash


class BatchTests(unittest.TestCase):
    def fixture(self):
        from modules.datagen.pipelines.planning import EpisodeSummary
        from tests.datagen.test_ledger import plan

        p = plan()
        return p, EpisodeSummary


    def test_nonempty_reweighting_is_rejected_before_selection_and_export(self):
        from types import SimpleNamespace
        from modules.datagen.pipelines.planning import SelectionPolicy
        from modules.datagen.pipelines.planning import select_batch
        from modules.datagen.pipelines.planning import export_release

        policy = SelectionPolicy(
            targets={"behaviour": {"act": 0.5, "ask": 0.5}},
            max_tvd={"behaviour": 0.0},
            max_duplicate_fraction=1.0,
            near_duplicate_threshold=0.85,
        )
        self.assertEqual(policy.deliberate_reweighting, {})

        self.assertIn("empty_cohort", select_batch((), policy).blockers)
        with self.assertRaisesRegex(ValueError, "reweighting.*unsupported"):
            SelectionPolicy(
                **{
                    **policy.model_dump(mode="python"),
                    "deliberate_reweighting": {"act": 1 / 3},
                }
            )
        forged = policy.model_copy(update={"deliberate_reweighting": {"act": 1 / 3}})
        with self.assertRaisesRegex(ValueError, "reweighting.*unsupported"):
            select_batch((), forged)

        class NoLedgerWork:
            ...

        evidence = SimpleNamespace(
            policy=forged, workflow=SimpleNamespace(ledger=NoLedgerWork())
        )
        with self.assertRaisesRegex(ValueError, "reweighting.*unsupported"):
            export_release(None, evidence)
