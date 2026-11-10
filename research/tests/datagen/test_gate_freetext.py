from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unittest
from fractions import Fraction
from pathlib import Path

from modules.datagen.gate_freetext import (
    CALIBRATED_LENGTH_RATIO,
    CALIBRATED_RECALL_BLOCK,
    CALIBRATED_RECALL_FLAG,
    GateConfig,
    build_parser,
    evaluate_lines,
    main,
    split_of,
)


ROOT = Path(__file__).resolve().parents[2]


def _lines(rows):
    return [json.dumps(row, ensure_ascii=False) for row in rows]


def _report(rows, **overrides):
    if "enabled" not in overrides:
        overrides = {**overrides, "enabled": True}
    config = GateConfig(**overrides)
    return evaluate_lines(_lines(rows), config)


def _blocked(report, row_id):
    return {reason for reason, ids in report["blocked_ids"].items() if row_id in ids}


def _flagged(report, row_id):
    return {reason for reason, ids in report["flagged_ids"].items() if row_id in ids}


class FreeTextGateTest(unittest.TestCase):


    def test_split_segments_still_score_the_label(self):
        row = _row("split-seg", [("user", LONG)], _call("shop.note", note="zzinvented"), parts=2)
        report = _report([row])
        self.assertEqual(_blocked(report, "split-seg"), {"fuzzy_low_recall"})


    def test_gate_off_blocks_nothing(self):
        row = _row("invented", [("user", LONG)], _call("shop.note", note="zzinvented"))
        report = _report([row], enabled=False)
        self.assertEqual(report["blocked"], 0)
        self.assertEqual(report["total"], 1)
        self.assertFalse(report["enabled"])
        self.assertEqual(report["fuzzy_values"], 0)


    def _temp_dir(self):
        import tempfile
        return tempfile.TemporaryDirectory()


if __name__ == "__main__":
    unittest.main()
