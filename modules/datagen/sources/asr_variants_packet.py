from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import re
from pathlib import Path

from modules.agent.v75 import prompt as AP
from modules.datagen.agents.prompts import rules as R
from modules.datagen.agents.prompts.router import route_v75pkg, v75pkg_hint, with_speech

ROOT = Path(__file__).resolve().parents[3]
SPEECH_RE = re.compile(r"<user_speech(?: turn=\"history\")?>\n.*?\n</user_speech>", re.S)
RULES_NAME = "v2us_en2_aod"


def _jl(path: Path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def as_turn(block: str, history: bool) -> str:

    lines = block.replace("\r\n", "\n").strip().split("\n")
    lines[0] = HIST_HEAD if history else HEAD
    out = "\n".join(lines)
    check_block(out)
    return out


def clean_block(text: str) -> str:
    return f"{HEAD}\n{gip_style(text)}\n{TAIL}"


def load_cache(path: Path) -> dict[str, str]:
    out = {}
    for r in _jl(path):
        block = r.get("user_speech") or r.get("block") or r.get("text")
        out[r["audio"]] = block.replace("\r\n", "\n").strip()
    return out


def user_turns(train_path: Path) -> dict[str, list[tuple[str, str]]]:

    out = {}
    for s in _jl(train_path):
        out[s["id"]] = [(h["audio"], h["audio_text"]) for h in s.get("history", [])
                        if h.get("role") == "user" and h.get("audio")] + [(s["audio"], s["audio_text"])]
    return out


def _user_msgs(msgs: list[dict]) -> list[int]:
    return [i for i, m in enumerate(msgs) if m.get("role") == "user"
            and not (m.get("content") or "").lstrip().startswith("<tool_response>")]


if __name__ == "__main__":
    raise SystemExit(main())
