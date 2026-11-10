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

from modules.asr.rule_safety.lab.provider import HTTPProvider, PROMPTS, ReplayProvider
from modules.asr.rule_safety.lab.runner import EvaluatorPort, atomic, complete_downstream, downstream_gate, lock, read, run
from modules.asr.rule_safety.lab.schema import (LITERAL_ABSTAIN, LITERAL_APPLY, LabError, apply_rule, canonical, digest, evaluate,
                                         fraction, strict_json, validate_rule, validate_splits)


class LabTests(unittest.TestCase):

    def execute(self, name="run", **kwargs):
        values = dict(dev=self.dev, sealed=self.sealed, split=self.split,
                      provider=ReplayProvider(self.tape), evaluation_store=self.root / "plans")
        values.update(kwargs)
        return run(self.root / name, **values)


    def test_agent_extras_cannot_replace_trusted_checks(self):
        bad = self.literal()
        tape = [{"rule": bad, "extras": {"tests": [{"pass": True}], "self_rating": 1,
                 "sealed_pass": True, "downstream": {"accept": True}}}, {"issues": []}] * 3
        result = self.execute(provider=ReplayProvider(tape))
        self.assertEqual(result["status"], "rejected")
        self.assertEqual((result["rounds"], result["calls"]), (3, 6))


    def test_exclusive_run_lock(self):
        with lock(self.root / "run"):
            with self.assertRaises(LabError):
                self.execute()


    def test_trusted_port_pair_gate_and_frozen_binding(self):

        result = self.execute(evaluator=self.evaluator())
        self.assertEqual(result["status"], "admitted_candidate")
        self.assertFalse(result["runtime_activation"])
        self.assertIn("downstream", result["frozen"])


    def test_same_evaluator_can_supply_verified_downstream_evidence_later(self):
        self.execute()
        port = self.evaluator(lambda receipt: receipt.update(kind="unverified"))
        result = complete_downstream(self.root / "run", evaluator=port)
        self.assertEqual(result["status"], "pending")
        result = complete_downstream(self.root / "run", evaluator=self.evaluator())
        self.assertEqual(result["status"], "admitted_candidate")
        self.assertEqual(result["completion"]["calls"], 2)
        changed = self.evaluator()
        changed.identity["checkpoint_hash"] = digest("changed-checkpoint")
        with self.assertRaises(LabError):
            complete_downstream(self.root / "run", evaluator=changed)

    def test_initial_evaluator_pending_can_complete_with_same_identity(self):
        pending = self.evaluator(lambda receipt: receipt.update(kind="unverified"))
        self.assertEqual(self.execute(evaluator=pending)["status"], "pending")
        self.assertEqual(complete_downstream(self.root / "run", evaluator=self.evaluator())["status"],
                         "admitted_candidate")

    def test_downstream_completion_unknown_delivery_blocks_retry(self):
        self.execute()
        port = self.evaluator()
        def interrupt(frozen):
            raise KeyboardInterrupt()
        broken = EvaluatorPort(port.identity, interrupt)
        with self.assertRaises(KeyboardInterrupt):
            complete_downstream(self.root / "run", evaluator=broken)
        with self.assertRaises(LabError):
            complete_downstream(self.root / "run", evaluator=port)


    def test_downstream_completion_budget_is_fixed(self):
        self.execute()
        port = self.evaluator(lambda receipt: receipt.update(kind="unverified"))
        for _ in range(3):
            self.assertEqual(complete_downstream(self.root / "run", evaluator=port)["status"], "pending")
        with self.assertRaises(LabError):
            complete_downstream(self.root / "run", evaluator=port)

    def test_author_receipts_and_acceptance_booleans_cannot_be_evidence(self):
        with self.assertRaises(LabError):
            self.execute(evaluator={"accepted": True, "pairs": []})
        forged = self.evaluator(lambda r: r.update(accepted=True))
        self.assertEqual(self.execute(evaluator=forged)["status"], "rejected")


if __name__ == "__main__":
    unittest.main()
