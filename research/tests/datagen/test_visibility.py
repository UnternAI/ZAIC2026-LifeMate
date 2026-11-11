import unittest

from modules.datagen.contracts.core import ArtifactRef
from modules.datagen.contracts.core import CaseVersion
from modules.datagen.contracts.core import DecisionEvidence
from modules.datagen.contracts.core import DecisionGen
from modules.datagen.contracts.core import IntentContract
from modules.datagen.contracts.core import SolverAttempt
from modules.datagen.contracts.core import ToolCall
from modules.datagen.contracts.core import VisiblePacket
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.runtime.rendering.visibility import TurnPrefix
from modules.datagen.runtime.rendering.visibility import project_review
from modules.datagen.runtime.rendering.visibility import project_solver

H = "a" * 64


class VisibilityTests(unittest.TestCase):


    def test_only_contiguous_completed_observations_enter_solver_packet(self):
        case = case_fixture()
        attempt = prefix_fixture(
            case, decisions=(evidence(), evidence(1, pending=True))
        )
        self.assertEqual(len(project_solver(case, attempt).observations), 1)
        with self.assertRaises(ValueError):
            project_solver(
                case,
                attempt.model_copy(
                    update={"decisions": (evidence(pending=True), evidence(1))}
                ),
            )
        with self.assertRaises(ValueError):
            project_solver(
                case, attempt.model_copy(update={"decisions": (evidence(2),)})
            )


if __name__ == "__main__":
    unittest.main()
