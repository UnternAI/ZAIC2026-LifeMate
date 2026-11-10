import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from modules.asr_rule_lab.provider import HTTPProvider, PROMPTS, ReplayProvider
from modules.asr_rule_lab.runner import EvaluatorPort, atomic, downstream_gate, lock, read, run
from modules.asr_rule_lab.schema import (LabError, apply_rule, canonical, digest, evaluate,
                                         fraction, strict_json, validate_rule, validate_splits)


class LabTests(unittest.TestCase):

    def execute(self, name="run", **kwargs):
        values = dict(dev=self.dev, sealed=self.sealed, split=self.split,
                      provider=ReplayProvider(self.tape), evaluation_store=self.root / "plans")
        values.update(kwargs)
        return run(self.root / name, **values)


    def test_exclusive_run_lock(self):
        with lock(self.root / "run"):
            with self.assertRaises(LabError):
                self.execute()


    def test_trusted_port_pair_gate_and_frozen_binding(self):

        result = self.execute(evaluator=self.evaluator())
        self.assertEqual(result["status"], "admitted_candidate")
        self.assertFalse(result["runtime_activation"])
        self.assertIn("downstream", result["frozen"])

    def test_author_receipts_and_acceptance_booleans_cannot_be_evidence(self):
        with self.assertRaises(LabError):
            self.execute(evaluator={"accepted": True, "pairs": []})
        forged = self.evaluator(lambda r: r.update(accepted=True))
        self.assertEqual(self.execute(evaluator=forged)["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
