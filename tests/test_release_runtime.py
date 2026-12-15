"""Offline smoke tests using invented inputs only."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from modules.asr.user_speech import build, render_agree_or_dual

ROOT = Path(__file__).resolve().parents[1]


class RuntimeTests(unittest.TestCase):
    def test_same_transcript_appears_once(self):
        text = "Lớp học màu tím"
        block = build({"main": text, "alt_whisper": text})
        self.assertEqual(render_agree_or_dual(block).count(text), 1)

    def test_distinct_transcripts_are_labelled(self):
        block = build({"main": "Vườn sao tím", "alt_whisper": "Vườn sao xanh"})
        rendered = render_agree_or_dual(block)
        self.assertIn("gipformer: Vườn sao tím", rendered)
        self.assertIn("whisper: Vườn sao xanh", rendered)

    def test_offline_entrypoint_with_fictional_environment(self):
        with TemporaryDirectory() as directory:
            split = Path(directory) / "demo"
            split.mkdir()
            (split / "demo_tools_catalog.json").write_text('{"apps":[]}')
            (split / "demo.jsonl").write_text('{"id":"demo-orchid"}\n')
            (split / "zaic_tools.py").write_text(
                "class ToolEnv:\n"
                "    def __init__(self, split, sample_id, root):\n"
                "        assert split == 'demo' and sample_id == 'demo-orchid'\n"
                "    def get_tool_calls(self): return []\n"
                "    def get_state_hash(self): return 'unit-test'\n"
            )
            out = Path(directory) / "out"
            env = dict(os.environ, DATA_DIR=str(split), RESULT_DIR=str(out),
                       PYTHON=sys.executable, AGENT="modules.agent.base:NoopAgent")
            subprocess.run(["bash", "inference_pipeline/run.sh"], cwd=ROOT, env=env,
                           check=True, capture_output=True, text=True)
            record = json.loads((out / "submission.jsonl").read_text())
            self.assertEqual(record["state_hash"], "unit-test")
            self.assertEqual(record["tool_calls"], [])
