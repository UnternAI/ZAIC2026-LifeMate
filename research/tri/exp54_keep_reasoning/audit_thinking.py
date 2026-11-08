from __future__ import annotations

import argparse
import collections
import json
import re
import statistics as S


def words(t):
    return re.findall(r"\w+", t.lower())


def rep_ngram(w, n=4):
    g = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    return 0.0 if not g else 1 - len(set(g)) / len(g)


def rep_sent(t):
    sents = [words(s) for s in re.split(r"[.!?\n]+", t)]
    sents = [s for s in sents if len(s) >= 4]
    seen, dup = [], 0
    for s in sents:
        ss = set(s)
        if any(len(ss & p) / max(1, len(ss | p)) >= 0.8 for p in seen):
            dup += 1
        seen.append(ss)
    return 0.0 if not sents else dup / len(sents)


def measure(t, tok):
    w = words(t)
    rn, rs = rep_ngram(w), rep_sent(t)
    return {"tok": len(tok(t, add_special_tokens=False)["input_ids"]), "words": len(w), "rep_ngram": rn, "rep_sent": rs,
            "hedge_per100": 100 * len(HEDGE.findall(t)) / max(1, len(w)), "loop": rs >= 0.3 or rn >= 0.35}


if __name__ == "__main__":
    main()
