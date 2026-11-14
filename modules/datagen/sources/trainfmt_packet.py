from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path

from modules.datagen.sources.asr_variants_packet import SPEECH_RE, VERSIONS, check_block

ROOT = Path(__file__).resolve().parents[3]
MODEL = "qwen4-max-preview"


def _jl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def _agent(split: str, rules: str):
    from modules.agent.v9 import V9Agent, V9Config
    from modules.datagen.sources.train_steps import _Renderer

    agent = V9Agent(V9Config(asr_post=(), speech_placebo=False), llm=_Renderer(), transcriber=lambda s: {})
    agent.setup(split)
    agent.cfg.rules = rules
    return agent


def strip_hint(system: str) -> str:
    from modules.datagen.agents.prompts.rules import THINKING_HINTS_V8

    for h in THINKING_HINTS_V8:
        if system.endswith(h):
            return system[: -len(h)]
    raise ValueError("system prompt does not end with a known teacher hint")


if __name__ == "__main__":
    sys.exit(main())
