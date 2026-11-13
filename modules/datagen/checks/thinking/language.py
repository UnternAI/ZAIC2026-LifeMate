from __future__ import annotations

import re
from dataclasses import dataclass

from modules.datagen.contracts.thinking import ThinkingStatus

CRITERION = "thinking_language"


WORD = re.compile(r"[^\W\d_]+")
MIN_WORDS = 5
PASS_SHARE = 0.30
LANGUAGE_POLICY_VERSION = "vietnamese_with_technical_terms.v1"

CODEISH = re.compile(r"`[^`]*`|\b\w*[_.]\w*\d*\w*\b|\b\w*\d\w*\b")


@dataclass(frozen=True)
class LanguageCheck:
    criterion_id: str
    status: ThinkingStatus
    observed: str
    expected: str
    share: float | None


def vietnamese_share(thinking: str) -> float | None:

    words = [
        word
        for word in WORD.findall(CODEISH.sub(" ", COPIED.sub(" ", thinking or "")))
        if word.casefold() not in TECHNICAL_TERMS
    ]
    if len(words) < MIN_WORDS:
        return None
    return sum(bool(VI_CHAR.search(w)) for w in words) / len(words)


def english_sentences(thinking: str) -> list[str]:

    text = CODEISH.sub(" ", COPIED.sub(" ", thinking or ""))
    out = []
    for seg in SEGMENT.findall(text):
        words = [
            w.lower() for w in WORD.findall(seg) if w.casefold() not in TECHNICAL_TERMS
        ]
        if len(words) < 4:
            continue
        fn = {w for w in words if w in EN_FUNC}
        vi = sum(bool(VI_CHAR.search(w)) for w in words) / len(words)
        if (len(fn) >= 3 and vi <= 0.15) or (
            len(fn) >= 2 and vi == 0
        ):
            out.append(seg.strip()[:80])
    return out


ENGLISH_MAX_VI_SHARE = 0.50


ENGLISH_MAX_CHARS = 1355


def is_english(thinking: str) -> bool:

    share = vietnamese_share(thinking)
    return share is None or share < ENGLISH_MAX_VI_SHARE


def check_language(thinking: str) -> LanguageCheck:
    share = vietnamese_share(thinking)
    if share is None or share >= PASS_SHARE:
        return LanguageCheck(
            CRITERION,
            ThinkingStatus.PASS,
            "Vietnamese" if share is not None else "too short to judge",
            "thinking written in Vietnamese",
            share,
        )
    return LanguageCheck(
        CRITERION,
        ThinkingStatus.FAIL,
        f"Vietnamese word share {share:.2f} < {PASS_SHARE}",
        "thinking written in Vietnamese",
        share,
    )
