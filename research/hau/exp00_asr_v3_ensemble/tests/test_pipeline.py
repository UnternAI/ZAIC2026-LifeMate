import json
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'ensemble'))
from data_policy import train_path
from user_speech import build, coverage_ok, render
from speech_check import check, evidence_for_item, pick_slot
from term_control import Lexicon, nearest_en
sys.path.insert(0, str(ROOT / 'training'))
import whisper_v2_data


class PipelineTests(unittest.TestCase):


    def test_ambiguous_nearest_word_abstains(self):
        self.assertIsNone(nearest_en('testx', Lexicon({}, {'testa': 2, 'testb': 2}, {})))


if __name__ == '__main__':
    unittest.main()
