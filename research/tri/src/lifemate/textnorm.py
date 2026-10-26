from __future__ import annotations

import re
import unicodedata


def _num(m: re.Match) -> str:
    raw = m.group(0).replace(".", "").replace(",", "")
    if re.fullmatch(r"0\d+", raw):
        return " " + " ".join(DIG[int(c)] for c in raw) + " "
    try:
        return " " + int_words(int(raw)) + " "
    except ValueError:
        return " " + m.group(0) + " "


def key(tok: str) -> str:
    d = unicodedata.normalize("NFD", tok)
    tone = [c for c in d if c in TONES]
    base = unicodedata.normalize("NFC", "".join(c for c in d if c not in TONES))
    return base + (TONES[tone[-1]] if tone else "")


def lenient(tok: str) -> str:
    return key(LENIENT.get(tok, tok))


def align(r: list[str], h: list[str], kf=key) -> list[tuple[str, str, str]]:

    rk, hk = [kf(t) for t in r], [kf(t) for t in h]
    n, m = len(r), len(h)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (rk[i - 1] != hk[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (rk[i - 1] != hk[j - 1]):
            ops.append(("=" if rk[i - 1] == hk[j - 1] else "S", r[i - 1], h[j - 1]))
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops.append(("D", r[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", h[j - 1]))
            j -= 1
    return ops[::-1]
