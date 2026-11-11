from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from ..model.verdict import ThinkingStatus

CRITERION = "hint_leak"


WORD = re.compile(r"[^\W\d_]+")


VI_N = 6


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", COPIED.sub(" ", text or "")).lower()
    return [w for w in WORD.findall(text) if len(w) > 1]


def _ngrams(tokens: list[str]) -> set[tuple[str, ...]]:
    out = set()
    en = [t for t in tokens if not VI_CHAR.search(t) and t not in STOP_EN]
    vi_run = [t for t in tokens if t not in STOP_VI and t not in STOP_EN]
    out |= {tuple(en[i:i + 3]) for i in range(len(en) - 2)
            if not any(VI_CHAR.search(w) for w in en[i:i + 3])}
    out |= {tuple(vi_run[i:i + VI_N]) for i in range(len(vi_run) - VI_N + 1)
            if sum(bool(VI_CHAR.search(w)) for w in vi_run[i:i + VI_N]) >= 2}
    return out - GENERIC


def rule_prose(hint: str) -> str:

    return EXAMPLE_RE.sub("\n", hint)


@lru_cache(maxsize=8)
def hint_ngrams(hints: tuple[str, ...]) -> frozenset:
    out = set()
    for h in hints:
        out |= _ngrams(_tokens(rule_prose(h)))
    return frozenset(out)


@dataclass(frozen=True)
class HintLeakCheck:
    criterion_id: str
    status: ThinkingStatus
    observed: str
    shared: tuple[tuple[str, ...], ...] = ()


def check_hint_leak(reasoning: str, visible: str = "", hints: tuple[str, ...] | None = None) -> HintLeakCheck:
    hints = hints if hints is not None else known_hints()
    shared = (_ngrams(_tokens(reasoning)) & hint_ngrams(tuple(hints))) - _ngrams(_tokens(visible))
    if shared:
        sample = sorted(shared)[:3]
        return HintLeakCheck(CRITERION, ThinkingStatus.FAIL,
                             "thinking reuses hint wording: " + "; ".join(" ".join(s) for s in sample), tuple(sorted(shared)))
    return HintLeakCheck(CRITERION, ThinkingStatus.PASS, "no hint wording")
