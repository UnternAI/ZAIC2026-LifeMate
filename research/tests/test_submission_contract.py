from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from common.env import load_samples
from inference_pipeline.jsonl_match import scored_match
from inference_pipeline.mount import resolve_data_mount
from inference_pipeline.run import load_agent, predict_sample, submission_row
from modules.agent.base import NoopAgent

REPO = Path(__file__).resolve().parent.parent


class _Env:
    def get_tool_calls(self):
        return []

    def get_state_hash(self):
        return "abc"


def test_noop_one_train_sample():
    agent = load_agent("modules.agent.base:NoopAgent")
    agent.setup("train")
    sample = load_samples("train")[0]
    row, elapsed = predict_sample(agent, sample, "train")
    assert row["id"] == sample["id"]
    assert row["tool_calls"] == []
    assert isinstance(row["state_hash"], str) and row["state_hash"]
    assert isinstance(row["time"], int) and row["time"] >= 0
    assert elapsed >= 0


if __name__ == "__main__":
    main()
