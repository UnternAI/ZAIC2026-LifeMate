from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from lifemate.spoken import to_spoken

TOK = re.compile(r"\w+")


def toks(s) -> list[str]:
    return TOK.findall(unicodedata.normalize("NFC", str(s)).lower())


def f1(a: list[str], b: list[str]) -> float:
    if not a or not b:
        return float(a == b)
    ca, cb = collections.Counter(a), collections.Counter(b)
    c = sum((ca & cb).values())
    if not c:
        return 0.0
    p, r = c / len(a), c / len(b)
    return 2 * p * r / (p + r)


def best_span(src: list[str], gold: list[str]) -> float:
    best, n = 0.0, len(src)
    gs = set(gold)
    for i in range(n):
        if src[i] not in gs:
            continue
        for j in range(i + 1, min(n, i + 3 * len(gold) + 3) + 1):
            if src[j - 1] in gs:
                best = max(best, f1(src[i:j], gold))
    return best


def contiguous(src: list[str], gold: list[str]) -> bool:
    n = len(gold)
    return any(src[i:i + n] == gold for i in range(len(src) - n + 1)) if n else False


def strings(o, out):
    if isinstance(o, dict):
        for v in o.values():
            strings(v, out)
    elif isinstance(o, list):
        for v in o:
            strings(v, out)
    elif isinstance(o, str):
        out.append(o)


if __name__ == "__main__":
    main()
