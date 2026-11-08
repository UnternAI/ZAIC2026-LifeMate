import copy
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import blind_generate as g
from blind_benchmark import load_bank, materialize_candidate
from blind_contract import teacher_packet
from prepare import load, save, digest


class BlindPipelineTests(unittest.TestCase):


    def test_budget_fixed_and_failure_reservation_consumes(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d); budget = g.Budget(out, 2)
            budget.reserve('a'); budget.reserve('a'); budget.reserve('b')
            self.assertEqual(len(budget.value['reserved']), 2)
            with self.assertRaises(RuntimeError): budget.reserve('c')
            with self.assertRaises(ValueError): g.Budget(out, 3)


if __name__=='__main__':unittest.main()
