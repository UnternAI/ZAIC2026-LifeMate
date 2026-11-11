from __future__ import annotations

import collections
import hashlib
import json
import zipfile
from pathlib import Path

from common.env import load_samples
from modules.agent.v75 import V75Agent
from modules.agent.v75 import V75Config
from modules.agent.v75.agent import user_audio_paths
from modules.agent.v75.local_eval import cache_lookup
from modules.agent.v75.local_eval import load_asr_cache
from modules.agent.v75.prompt import dump_result
from modules.agent.v75.spoken import to_spoken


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


def user_texts(x: dict) -> dict[str, str]:
    out = {x["audio"]: to_spoken(x["audio_text"])}
    for h in x.get("history", []):
        if h.get("role") == "user" and h.get("audio"):
            out[h["audio"]] = to_spoken(h["audio_text"])
    return out


def new_agent() -> V75Agent:
    agent = V75Agent(
        V75Config(asr_post=(), speech_placebo=False),
        llm=_Renderer(),
        transcriber=lambda s: {},
    )
    agent.setup("train")
    return agent
