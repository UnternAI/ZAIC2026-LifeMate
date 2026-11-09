from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from interleave import ARMS, interleave


class Interleave(unittest.TestCase):
    def test_three_seeds_cover_every_arm_and_rotate(self):
        ids = ["syn_a", "syn_b"]
        plan = interleave(ids)
        self.assertEqual(len(plan), 3 * len(ids) * len(ARMS))
        self.assertEqual({row["seed"] for row in plan}, {0, 1, 2})
        for seed in (0, 1, 2):
            rows = [row for row in plan if row["seed"] == seed]
            self.assertEqual(rows[0]["arm"], ARMS[seed % len(ARMS)])
            for sample_id in ids:
                arms = [row["arm"] for row in rows if row["id"] == sample_id]
                self.assertEqual(set(arms), set(ARMS))
                self.assertEqual(len(arms), len(ARMS))


if __name__ == "__main__":
    unittest.main()
