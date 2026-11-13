from __future__ import annotations

import json
import re
from dataclasses import dataclass

from modules.datagen.contracts.thinking import ThinkingStatus

CRITERION = "step_grounding"
IDLIKE = re.compile(
    r"\b(?=[\w-]*[A-Za-z])(?=[\w-]*\d)[A-Za-z][\w-]*\b|\b[a-z]+_[a-z0-9_]+\b"
)
NUM = re.compile(r"\d[\d.,]*\d|\d")
WORD = re.compile(r"[^\W_]+")


@dataclass(frozen=True)
class GroundingCheck:
    criterion_id: str
    status: ThinkingStatus
    observed: str
    applicable: bool = True


def _strings(obj, out: set[str]) -> set[str]:
    if isinstance(obj, dict):
        for v in obj.values():
            _strings(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _strings(v, out)
    elif isinstance(obj, str) and len(obj.strip()) >= 4:
        out.add(obj.strip().lower())
    return out


def result_evidence(results: list[str]) -> tuple[set[str], set[str], set[str]]:

    ids, nums, strs = set(), set(), set()
    for r in results:
        ids |= set(IDLIKE.findall(r))
        nums |= _digits(r)
        try:
            _strings(json.loads(r), strs)
        except (json.JSONDecodeError, TypeError):
            pass
    return ids, nums, strs


def user_phrases(utterance: str) -> set[str]:
    text = utterance or ""
    lines = [
        ln.split(":", 1)[1]
        for ln in text.splitlines()
        if ln.startswith(("main:", "alt_whisper:", "gipformer:", "whisper:"))
    ] or [ln for ln in text.splitlines() if not ln.startswith(("<user_speech", "</user_speech"))] or [text]
    out = set()
    for ln in lines:
        w = [x.lower() for x in WORD.findall(ln)]
        out |= {f"{a} {b}" for a, b in zip(w, w[1:])} - GENERIC
    return out
