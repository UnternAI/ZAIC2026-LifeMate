import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "authored_gap_report.py"
spec = importlib.util.spec_from_file_location("authored_gap_report", SCRIPT)
gr = importlib.util.module_from_spec(spec)
sys.modules["authored_gap_report"] = gr
spec.loader.exec_module(gr)


class GapReportTest(unittest.TestCase):

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()


    def test_declarations_and_names(self):
        d = gr.measure_declarations(self.scan, self.cat, "authored")
        self.assertEqual(d["tools"], 3)
        self.assertEqual(d["apps"], 1)
        self.assertAlmostEqual(d["returns_token"], 200 / 3)
        self.assertEqual(d["tools_per_app"], 3)
        self.assertTrue(gr.english_name("quill_notes"))
        self.assertTrue(gr.english_name("list_notes") and gr.english_name("sku_qty"))
        self.assertFalse(gr.english_name("trang_thai"))
        self.assertFalse(gr.english_name("ghi_chu"))

    def test_result_rows(self):
        res = gr.measure_results(self.scan)
        self.assertEqual(res["n"], 3)
        self.assertAlmostEqual(res["id_first"], 200 / 3)
        self.assertEqual(res["alphabetical"], 0.0)
        self.assertEqual(res["fields_median"], 3)

    def test_label_habits(self):
        lb = gr.measure_labels(self.scan)
        self.assertEqual(lb["writes"], 2)
        self.assertEqual(lb["optional"], 50.0)
        self.assertEqual(lb["free_args"], 1)
        self.assertEqual(lb["verbatim"], 100.0)
        self.assertEqual(lb["reads"], 2)
        self.assertEqual(lb["filter"], 50.0)
        self.assertEqual(lb["no_read"], 50.0)
        self.assertEqual(lb["no_read_session"], 50.0)


    @staticmethod
    def _r(name, kind):
        r = gr.Row()
        r.kind, r.call, r.decl = "call", (name, {}), {name: {"kind": kind}}
        return r


if __name__ == "__main__":
    unittest.main()
