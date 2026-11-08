import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import generator_benchmark as gb
from generate import public_packet
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

class GeneratorQATests(unittest.TestCase):


    def test_budget_caps_36_unique_reservations_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp);b=gb.Budget(path)
            for i in range(36):b.reserve(str(i))
            b=gb.Budget(path);b.reserve('0')
            with self.assertRaises(RuntimeError):b.reserve('excess')
            self.assertEqual(len(b.value['reserved']),36)


if __name__=='__main__':unittest.main()
