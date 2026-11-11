from __future__ import annotations

import argparse
import ast
import collections
import json
from datetime import date
from pathlib import Path

from common.env import REPO_ROOT
from common.env import load_samples
from modules.agent.v75.spoken import to_spoken

from modules.datagen.sft.build import jl
from modules.datagen.sft.build import lam_copy
from modules.datagen.sft.build import prompt_key
from modules.datagen.sft.rows import action_call
from modules.datagen.sft.rows import last_user_span
from modules.datagen.sft.rows import source_of
from modules.datagen.sft.rows import step_of
from modules.datagen.sft.rows import tool_specs
from modules.datagen.checks.thinking.fidelity import is_fuzzy
from modules.datagen.checks.thinking.step import leak_words
from modules.datagen.agents.prompts.rules import (
    THINKING_HINT_V8_CURRENT as THINKING_HINT_V8,
)
from modules.datagen.sources.sft_temporal_extra import OLD_R3_HINT
from modules.datagen.sources.sft_temporal_extra import with_sft_users
from modules.agent.v75.agent import user_audio_paths
from modules.agent.v75.local_eval import cache_lookup
from modules.agent.v75.local_eval import load_asr_cache
from modules.agent.v75.prompt import dump_result

from modules.datagen.sources.train_steps import behaviour
from modules.datagen.sources.train_steps import new_agent
from modules.datagen.sources.train_steps import user_texts
from modules.datagen.sources.train_steps import visible_text
from modules.datagen.sources.train_steps import write_packet

MODEL = "qwen4-max-preview"


def contained(messages: list[dict], prompt: str) -> bool:
    pos = 0
    for m in messages:
        text = m.get("content") or ""
        if not text:
            continue
        j = prompt.find(text, pos)
        if j < 0:
            return False
        pos = j + len(text)
    return True


REMOVED_TOOLS = (
    "speech.verify",
    "speech_verify",
)


def _canon(v) -> str:

    if isinstance(v, str):
        try:
            parsed = json.loads(v)
        except (json.JSONDecodeError, ValueError):
            return v
        if isinstance(parsed, str):
            return v
        v = parsed
    return json.dumps(v, ensure_ascii=False, sort_keys=True)


def same_call(call, gold, spec: dict | None = None) -> bool:

    if (
        call is None
        or gold is None
        or call[0] != gold["name"]
        or set(call[1]) != set(gold["arguments"])
    ):
        return False
    return all(
        _canon(call[1][k]) == _canon(v)
        or (isinstance(v, str) and is_fuzzy(spec or {}, k))
        for k, v in gold["arguments"].items()
    )
