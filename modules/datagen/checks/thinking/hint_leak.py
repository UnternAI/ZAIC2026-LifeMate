from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

from modules.datagen.contracts.thinking import ThinkingStatus

CRITERION = "hint_leak"


WORD = re.compile(r"[^\W\d_]+")


VI_N = 6


def _tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", COPIED.sub(" ", text or "")).lower()
    return [
        w for w in WORD.findall(text) if len(w) > 1
    ]


def _ngrams(tokens: list[str]) -> set[tuple[str, ...]]:
    out = set()


    runs, cur = [], []
    for t in tokens:
        if VI_CHAR.search(t):
            runs.append(cur)
            cur = []
        elif t not in STOP_EN:
            cur.append(t)
    runs.append(cur)
    for en in runs:
        out |= {tuple(en[i : i + 3]) for i in range(len(en) - 2)}
    vi_run = [t for t in tokens if t not in STOP_VI and t not in STOP_EN]
    out |= {
        tuple(vi_run[i : i + VI_N])
        for i in range(len(vi_run) - VI_N + 1)
        if sum(bool(VI_CHAR.search(w)) for w in vi_run[i : i + VI_N]) >= 2
    }
    return out - GENERIC


def rule_prose(hint: str) -> str:

    return EXAMPLE_RE.sub("\n", hint)


@lru_cache(maxsize=8)
def hint_ngrams(hints: tuple[str, ...]) -> frozenset:
    out = set()
    for h in hints:
        out |= _ngrams(_tokens(rule_prose(h)))
    return frozenset(out)


def known_hints() -> tuple[str, ...]:

    import modules.datagen.agents.prompts.rules as rules

    unused = set(getattr(rules, "UNUSED_HINTS", ()))
    texts = [
        v
        for k, v in vars(rules).items()
        if isinstance(v, str) and k.isupper() and len(v) > 80 and k not in unused
    ]
    return (
        tuple(texts)
        + HISTORICAL_ENGLISH_HINT_PROSE
        + CLOSING_SENTENCES
    )


@dataclass(frozen=True)
class HintLeakCheck:
    criterion_id: str
    status: ThinkingStatus
    observed: str
    shared: tuple[tuple[str, ...], ...] = ()


def _reasoning_tokens(reasoning: str, visible: str) -> list[str]:

    if not visible:
        return _tokens(reasoning)
    vis = " ".join(unicodedata.normalize("NFC", visible).lower().split())


    text = unicodedata.normalize("NFC", COPIED.sub(keep, reasoning or "")).lower()
    return [w for w in WORD.findall(text) if len(w) > 1]


def _visible_tokens(visible: str) -> list[str]:

    text = unicodedata.normalize("NFC", visible or "").lower()
    return [w for w in WORD.findall(text) if len(w) > 1]


def check_hint_leak(
    reasoning: str, visible: str = "", hints: tuple[str, ...] | None = None
) -> HintLeakCheck:
    hints = hints if hints is not None else known_hints()
    shared = (
        _ngrams(_reasoning_tokens(reasoning, visible)) & hint_ngrams(tuple(hints))
    ) - _ngrams(_visible_tokens(visible))
    if shared:
        sample = sorted(shared)[:3]
        return HintLeakCheck(
            CRITERION,
            ThinkingStatus.FAIL,
            "thinking reuses hint wording: " + "; ".join(" ".join(s) for s in sample),
            tuple(sorted(shared)),
        )
    return HintLeakCheck(CRITERION, ThinkingStatus.PASS, "no hint wording")
