from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.textnorm import _num, align, key, norm

MAXN = 3


def fit(pairs):
    edits, occ = defaultdict(Counter), Counter()
    n_ref = n_err = 0
    for gold, hyp in pairs:
        r, h = norm(gold), norm(hyp)
        ops = align(r, h)
        n_ref += len(r)
        n_err += sum(op != "=" for op, _, _ in ops)
        for n in range(1, MAXN + 1):
            for i in range(len(r) - n + 1):
                occ[" ".join(r[i:i + n])] += 1
        i = 0
        while i < len(ops):
            if ops[i][0] == "=":
                i += 1
                continue
            j = i
            while j < len(ops) and ops[j][0] != "=":
                j += 1
            src = [t for op, t, _ in ops[i:j] if t]
            dst = [t for op, _, t in ops[i:j] if t]
            if 1 <= len(src) <= MAXN:
                edits[" ".join(src)][" ".join(dst)] += 1
            i = j
    table = {s: {"p": sum(c.values()) / occ[s], "to": dict(c.most_common(8))} for s, c in edits.items() if occ[s] >= 2}
    return {"wer": n_err / max(1, n_ref), "table": table}


def apply_one(tokens, model, r, alpha):
    out, i, T = [], 0, model["table"]
    while i < len(tokens):
        for n in range(MAXN, 0, -1):
            src = " ".join(tokens[i:i + n])
            e = T.get(src)
            if e and r.random() < min(0.9, e["p"] * alpha):
                choices, w = zip(*e["to"].items())
                dst = r.choices(choices, weights=w)[0]
                out += dst.split()
                i += n
                break
        else:
            out.append(tokens[i])
            i += 1
    return out


def wer(ref, hyp):
    ops = align(ref, hyp)
    return sum(op != "=" for op, _, _ in ops), len(ref)


if __name__ == "__main__":
    main()
