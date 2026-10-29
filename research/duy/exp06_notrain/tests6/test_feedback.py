from __future__ import annotations

import json
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from harness6 import Ext, GatedEnvironment6, L
from common.env import load_catalog, load_samples, new_env, zaic_tools
import feedback as F
from feedback import Feedback

CATALOG = load_catalog("train")
BANK = set((HERE / "bank.txt").read_text().split())
SAMPLES = [s for s in load_samples("train") if s["id"] in BANK]
BANK_TOOLS = sorted({n for s in SAMPLES for a in s["context"]["installed_apps"].values() for n in a["tools"]})
TOOLS = {L.model_name(n): L.CatalogTool(name=L.model_name(n), spec=CATALOG[n]) for n in BANK_TOOLS + [L.ASK]
         if n in CATALOG}
schema_error = zaic_tools("train").schema_error


def call(name, args):
    return SimpleNamespace(name=name, arguments=args)


def why_schema(tool, args):
    err = schema_error(tool.real, args, CATALOG)
    assert err, (tool.real, args)
    return "schema: " + err


class TestHelpers(unittest.TestCase):
    def test_names_match_exp02(self):
        self.assertEqual(F.ASK, L.ASK)
        for n in list(TOOLS)[:20]:
            self.assertEqual(F.model_name(TOOLS[n].real), L.model_name(TOOLS[n].real))
            self.assertEqual(F.real_name(n), L.real_name(n))


class TestMessages(unittest.TestCase):
    def check_len(self, msg):
        self.assertLessEqual(len(msg), F.MAX_CHARS, msg)
        self.assertTrue(msg.startswith(F.PREFIX))


    def test_one_of(self):
        t = pick(lambda t: bool(t.one_of))
        args = {k: v for k, v in fill(t).items() if not any(k in g for g in t.one_of)}
        fb = Feedback(TOOLS)
        msg = fb.message(why_schema(t, args), call(t.name, args), t, FakeGenv())
        self.check_len(msg)
        for g in t.one_of:
            self.assertIn("+".join(g), msg)
        refs = [q for g in t.one_of for q in g if t.props[q].get("x-ref")]
        alts = Feedback._ref_alts(t)
        if refs:
            self.assertEqual(fb.last["param"], "/".join(alts) if alts else refs[0])


class TestRepairs(unittest.TestCase):
    def setUp(self):
        self.w, self.p, self.r = xref_pair()


class TestIntegration(unittest.TestCase):
    ...


if __name__ == "__main__":
    unittest.main()
