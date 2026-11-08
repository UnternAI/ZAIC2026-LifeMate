from __future__ import annotations

import argparse
import collections
import json
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"
from build_requests import steps
from lifemate.agent import Agent, AgentConfig
from lifemate.asr import load_cache
from lifemate.data import load_catalog, load_split, user_audio_paths
from lifemate.spoken import to_spoken
from lifemate.textnorm import align, norm


def toneless(w: str) -> str:

    return unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", w) if c not in TONES))


def raw_tokens(s: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", s).lower())


def strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict):
        for x in v.values():
            yield from strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)


def msgs_text(msgs: list[dict]) -> str:
    parts = []
    for m in msgs:
        parts.append(m.get("content") or "")
        for c in m.get("tool_calls") or []:
            parts.append(json.dumps(c["function"]["arguments"], ensure_ascii=False))
    return " ".join(parts)


if __name__ == "__main__":
    main()
