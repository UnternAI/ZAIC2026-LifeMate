import unittest

try:
    import modules.datagen.contracts.feedback as feedback
except ImportError:
    feedback = None
from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import GateResult
from modules.datagen.contracts.core import TwinContract
from modules.datagen.contracts.core import ToolCall
from modules.datagen.contracts.core import canonical_hash
from tests.datagen.test_visibility import case_fixture

H = "a" * 64


class FeedbackTests(unittest.TestCase):

    def test_diagnosis_has_owner_scope_retests_and_fixed_criteria(self):
        value = issue()
        self.assertEqual(value.owner, "author")
        self.assertEqual(
            value.allowed_changes,
            ("reference_calls", "initial_world", "expected_terminal"),
        )
        self.assertTrue(
            value.observed
            and value.expected
            and value.invariants
            and value.required_retests
        )
        self.assertEqual(value.criteria_hash, H)
        with self.assertRaises(ValueError):
            feedback.diagnose(
                list(value.before_gates),
                [
                    feedback.DiagnosisEvidence(
                        criterion="CASE_SEMANTICS",
                        observed="bad",
                        expected="good",
                        origin="case",
                        evidence_refs=(REF,),
                        criteria_hash="b" * 64,
                        input_hash=H,
                    )
                ],
            )
