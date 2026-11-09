from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checks import fidelity_issue, unresolved_block
from replay import ASK, CATALOG, GOOD, HEAT, LIST


class Fidelity(unittest.TestCase):


    def test_ask_rejects_unknown_param_and_accepts_schema_name(self):
        bad = fidelity_issue(CATALOG, ASK, {"tool_name": HEAT, "params": ["colour"]}, "", "", "")
        good = fidelity_issue(CATALOG, ASK, {"tool_name": HEAT, "params": ["shelf_ref"]}, "", "", "")
        self.assertEqual(bad[0], "ask_param")
        self.assertIsNone(good)


if __name__ == "__main__":
    unittest.main()
