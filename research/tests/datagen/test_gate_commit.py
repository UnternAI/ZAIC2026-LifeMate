import hashlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from modules.datagen.checks.commit import GateCommitConfig
from modules.datagen.checks.commit import evaluate_row
from modules.datagen.checks.commit import holdout_unit
from modules.datagen.checks.commit import in_holdout
from modules.datagen.checks.commit import main
from modules.datagen.checks.commit import run_path


ROOT = Path(__file__).resolve().parents[2]


def row(row_id, system_text, turns, label):
    chunks = [f"<|im_start|>system\n{system_text}<|im_end|>\n"]
    for role, text in turns:
        chunks.append(f"<|im_start|>{role}\n{text}<|im_end|>\n")
    chunks.append(f"<|im_start|>assistant\n{label}<|im_end|>")
    return {"id": row_id, "segments": [["".join(chunks), 1]]}


def response(payload):
    return (
        "<tool_response>\n"
        + json.dumps(payload, ensure_ascii=False)
        + "\n</tool_response>"
    )


def base_tools():
    return [ADD, CHECKOUT, READ, ASK]


def decide(sample, **config):
    return evaluate_row(sample, GateCommitConfig(**config))


class GateCommitTests(unittest.TestCase):
    def test_config_default_is_disabled(self):
        self.assertFalse(GateCommitConfig().enabled)


if __name__ == "__main__":
    unittest.main()
