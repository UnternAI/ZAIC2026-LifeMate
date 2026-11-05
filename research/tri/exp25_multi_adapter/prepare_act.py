from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from lifemate.agent import Agent, AgentConfig
from lifemate.llm import TokenizerOnly
from lifemate.prompt import dump_result, tool_specs
from lifemate.speech_verify import SPEECH_SPEC, SPEECH_TOOL

END = "<|im_end|>"


def h01(s: str) -> float:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16) / 16 ** 12


def texts_of(x: dict, ex: dict, conv=lambda s: s) -> dict:

    users = [h for h in x.get("history", []) if h["role"] == "user"]
    said = [d["text"] for d in ex["input"]["dialogue"] if d["role"] == "user"]
    return {**{h["audio"]: conv(t) for h, t in zip(users, said)}, x["audio"]: conv(ex["input"]["utterance_text"])}


CONV = lambda s: s


if __name__ == "__main__":
    main()
