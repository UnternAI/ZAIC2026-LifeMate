from __future__ import annotations

import argparse
import collections
import hashlib
import json
import zipfile
from datetime import date
from pathlib import Path

from common.env import REPO_ROOT, load_samples
from modules.agent.v75 import V75Agent, V75Config
from modules.agent.v75.agent import user_audio_paths
from modules.agent.v75.local_eval import cache_lookup, load_asr_cache
from modules.agent.v75.prompt import dump_result
from modules.agent.v75.spoken import to_spoken

from ..model.rules import TEMPORAL_CURRENT_RULE
from ..checks.temporal import check_temporal


class _Renderer:


    def render(self, messages, tools, add_generation_prompt=True):
        return json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)

    def count_tokens(self, text):
        return len(text) // 3


def behaviour(x: dict) -> str:
    calls = x["label"]["tool_calls"]
    if not calls:
        return "empty"
    return "ask" if any(c["name"] == "sys.ask_missing_info" for c in calls) else "act"


def visible_text(msgs: list[dict]) -> str:
    return "\n".join(m.get("content") or "" for m in msgs)


if __name__ == "__main__":
    raise SystemExit(main())
