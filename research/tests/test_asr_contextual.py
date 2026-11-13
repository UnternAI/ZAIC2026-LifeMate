from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import nullcontext
import unittest

from modules.asr.contextual import select_hotwords, underthesea_entities
from modules.asr.gip import GipConfig
from modules.asr.hotwords import build_hotwords
from modules.asr.pipeline import ASRPipeline
from modules.asr.whisper import WhisperDecoder


class ContextTests(unittest.TestCase):


    def test_context_configuration_is_explicit_and_validated(self):
        self.assertEqual(GipConfig().hotword_policy, "legacy")
        with self.assertRaises(ValueError):
            GipConfig(hotword_policy="unknown")
        with self.assertRaises(ValueError):
            ASRPipeline(gip_decoder=object(), whisper_decoder=object(), whisper_prompt=True)


if __name__ == "__main__":
    unittest.main()
