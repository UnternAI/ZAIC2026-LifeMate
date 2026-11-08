from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

from forge_render import load_tokenizer, render_prompt, render_target

sys.path.insert(0, str(HERE))
from calctool import CALC_SPEC, CALC_TOOL


def sha(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def track_of(prompt: str) -> str:
    return "asr" if "<user_speech>" in prompt else "text"


def load_v5d(path: Path = V5D) -> dict:

    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        p = r["segments"][0][0]
        out[(r["id"], track_of(p), sha(p))] = r
    return out


def load_capture(path: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, open(path, encoding="utf-8"))}


def matched_rounds(tok, rec: dict, track: str, v5d: dict) -> list[tuple[int, dict, dict | None]]:

    out = []
    for i, rd in enumerate(rec["rounds"]):
        p = render_prompt(tok, rd["messages"], rd["tools"])
        out.append((i, rd, v5d.get((rec["id"], track, sha(p)))))
    return out
