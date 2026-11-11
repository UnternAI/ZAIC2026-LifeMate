from __future__ import annotations

import re
from dataclasses import dataclass

from ..model.verdict import ThinkingStatus

CRITERION = "thinking_language"


WORD = re.compile(r"[^\W\d_]+")
MIN_WORDS = 5
PASS_SHARE = 0.30


@dataclass(frozen=True)
class LanguageCheck:
    criterion_id: str
    status: ThinkingStatus
    observed: str
    expected: str
    share: float | None


def vietnamese_share(thinking: str) -> float | None:

    words = WORD.findall(COPIED.sub(" ", thinking or ""))
    if len(words) < MIN_WORDS:
        return None
    return sum(bool(VI_CHAR.search(w)) for w in words) / len(words)


def check_language(thinking: str) -> LanguageCheck:
    share = vietnamese_share(thinking)
    if share is None or share >= PASS_SHARE:
        return LanguageCheck(CRITERION, ThinkingStatus.PASS, "Vietnamese" if share is not None else "too short to judge",
                             "thinking written in Vietnamese", share)
    return LanguageCheck(CRITERION, ThinkingStatus.FAIL, f"Vietnamese word share {share:.2f} < {PASS_SHARE}",
                         "thinking written in Vietnamese", share)
