from __future__ import annotations

import json
import re
from itertools import combinations_with_replacement

PHONE_LEN = 11

PHONE_RE = re.compile(r"(?<!\d)0\d{8,11}(?!\d)")


def levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def known_numbers(*sources) -> set[str]:

    out = set()
    for s in sources:
        out |= set(PHONE_RE.findall(json.dumps(s, ensure_ascii=False)))
    return out


def match_known(digits: str, known: set[str], max_dist: int = 2) -> str | None:

    scored = sorted((levenshtein(digits, k), k) for k in known)
    if not scored or scored[0][0] > max_dist or scored[0][0] == 0:
        return None
    if len(scored) > 1 and scored[1][0] == scored[0][0]:
        return None
    return scored[0][1]


def repeat_candidates(digits: str, target: int = PHONE_LEN) -> list[str]:

    k = target - len(digits)
    out = set()
    if 1 <= k <= 2:
        for pos in combinations_with_replacement(range(len(digits)), k):
            s = digits
            for p in sorted(pos, reverse=True):
                s = s[:p + 1] + s[p] + s[p + 1:]
            out.add(s)
    elif -3 <= k <= -1:
        idx = [i for i in range(1, len(digits)) if digits[i] == digits[i - 1]]
        for drop in combinations_with_replacement(idx, -k):
            if len(set(drop)) == -k:
                out.add("".join(c for i, c in enumerate(digits) if i not in drop))
    return sorted(c for c in out if len(c) == target)


def digit_spans(toks: list[str]) -> list[tuple[int, int, str]]:

    from .vi_normalize import digit_string
    out, i = [], 0
    while i < len(toks):
        d, j = digit_string(toks, i)
        if d:
            out.append((i, j, d)); i = j; continue
        if re.fullmatch(r"\d+", toks[i]):
            j = i
            while j < len(toks) and re.fullmatch(r"\d+", toks[j]):
                j += 1
            s = "".join(toks[i:j])
            if len(s) >= 6:
                out.append((i, j, s)); i = j; continue
        i += 1
    return out


def spoken(digits: str) -> str:
    return " ".join(DIGIT_WORDS[int(c)] for c in digits)
