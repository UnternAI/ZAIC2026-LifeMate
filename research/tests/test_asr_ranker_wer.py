import unittest
from dataclasses import asdict
from scripts import asr_ranker_wer as r
from modules.asr.model_hotwords import ModelHotwordSelector, EntitySpan


class Extractor:
    ranked=False


class DiagnosticTests(unittest.TestCase):


    def test_cap_policy_fixed_before_outcomes(self):
        self.assertEqual(r.choose_cap(2048),2048)
        self.assertEqual(r.choose_cap(2049),8192)
        self.assertEqual(r.choose_cap(8192),8192)
        with self.assertRaises(ValueError):r.choose_cap(8193)


    def test_output_boundary(self):
        with self.assertRaises(ValueError):r.local(r.p.REPO/'docs/out')
        with self.assertRaises(ValueError):r.local(r.ROOT/'bad_environment'/'run')


if __name__=='__main__':unittest.main()
