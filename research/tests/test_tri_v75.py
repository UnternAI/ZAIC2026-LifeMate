import json
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from modules.agent.react import Catalog, ReactLoop, ToolExecutor
from modules.agent.provider import ProviderAgent, public_input
from modules.agent.v9 import V9Config, AgentContract
from modules.agent.v9.backend import repeated_ngram
from modules.agent.v9.harness import Agent as Harness, AgentConfig
from modules.agent.v9.prompt import RULES, RULES_BY_NAME
from modules.asr.user_speech import attach_blocks


class FakeLLM:
    def __init__(self, outputs):
        self.outputs, self.prompts = iter(outputs), []

    def render(self, messages, tools):
        return json.dumps([messages, tools], ensure_ascii=False)

    def count_tokens(self, text):
        return len(text) // 4

    def generate(self, prompts, episodes=None):
        self.prompts.extend(prompts)
        return [next(self.outputs) for _ in prompts]


class FakeEnv:
    def __init__(self):
        self.calls, self.validated = [], []


    def call(self, name, args):
        self.calls.append({"name": name, "arguments": args})
        return {"ok": True, "done": True, "items": []}


class AgentContractTests(unittest.TestCase):


    def _pay_sample(self):
        item = with_blocks(sample())
        item["context"]["installed_apps"]["pay"] = {"tools": ["pay.transfer"]}
        return item


    def test_ask_all_required_defaults_false(self):
        self.assertFalse(AgentConfig().ask_all_required)


    def test_missing_asr_never_uses_audio_text(self):
        obj, _ = agent([])
        with self.assertRaisesRegex(ValueError, "ASR_PROVIDER"):
            obj.run(sample(), FakeEnv())


    def test_loop_cut_locations(self):
        self.assertEqual(repeated_ngram([1, 2] * 4, 2, 4, 20)["kth_start"], 6)
        self.assertIsNone(repeated_ngram([1, 2, 3, 4], 2, 4, 20))


if __name__ == "__main__":
    unittest.main()
