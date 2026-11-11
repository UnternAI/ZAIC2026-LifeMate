from __future__ import annotations

import argparse
import ast
import collections
import json
from datetime import date
from pathlib import Path

from common.env import REPO_ROOT, load_samples
from modules.agent.v75.spoken import to_spoken

from ...sft.build import jl, lam_copy, prompt_key
from ...sft.rows import action_call, last_user_span, source_of, step_of, tool_specs
from ..checks.fidelity import is_fuzzy
from ..checks.step import leak_words
from ..model.rules import THINKING_HINT_V8_CURRENT as THINKING_HINT_V8
from .sft_temporal_extra import OLD_R3_HINT, with_sft_users
from modules.agent.v75.agent import user_audio_paths
from modules.agent.v75.local_eval import cache_lookup, load_asr_cache
from modules.agent.v75.prompt import dump_result

from .train_steps import behaviour, new_agent, to_openai, user_texts, visible_text, write_packet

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


REMOVED_TOOLS = ("speech.verify", "speech_verify")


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

    if call is None or gold is None or call[0] != gold["name"] or set(call[1]) != set(gold["arguments"]):
        return False
    return all(_canon(call[1][k]) == _canon(v) or (isinstance(v, str) and is_fuzzy(spec or {}, k))
               for k, v in gold["arguments"].items())


if __name__ == "__main__":
    raise SystemExit(main())
