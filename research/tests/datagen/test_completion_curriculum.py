from types import SimpleNamespace as NS
import unittest

from modules.datagen.sources.curriculum.policy import BATCH
from modules.datagen.sources.curriculum.policy import completion_issue
from modules.datagen.sources.curriculum.policy import paired_errors
from modules.datagen.sources.curriculum.policy import spoken_workflow_value


class CompletionCurriculumTests(unittest.TestCase):

    def test_batch_contains_both_sides_of_the_boundaries(self):
        self.assertEqual(
            {row.name for row in BATCH},
            {
                "commit",
                "prepare",
                "multi_task",
                "missing",
                "ambiguous",
                "inspect",
                "empty",
            },
        )
        self.assertEqual(
            {row.ask_kind for row in BATCH if row.behaviour == "ask"},
            {"missing_value", "ambiguous_ref"},
        )


    def test_compare_counts_fixed_and_introduced_on_the_same_ids(self):
        self.assertEqual(
            paired_errors(
                {"a": {"early_stop"}, "b": set()},
                {"a": {"extra_write"}, "b": {"extra_write"}},
            ),
            {
                "early_stop": {"before": 1, "after": 0, "fixed": 1, "introduced": 0},
                "extra_write": {"before": 0, "after": 2, "fixed": 0, "introduced": 2},
            },
        )
        with self.assertRaises(ValueError):
            paired_errors({"a": set()}, {"b": set()})
