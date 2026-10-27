from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_eval import utt_metrics
from lifemate.asr import load_cache
from lifemate.data import load_split
from lifemate.textnorm import align, lenient, norm


def stats(rows, key):
    n = sum(r["n"] for r in rows) or 1
    err = sum(r[key]["err"] for r in rows)
    errl = sum(r[key]["err_l"] for r in rows)
    crit = sum(r[key]["crit"] for r in rows)
    exact = sum(r[key]["exact"] for r in rows)
    cat_t, cat_e = Counter(), Counter()
    for r in rows:
        for c, v in r[key]["cat_tot"].items():
            cat_t[c] += v
            cat_e[c] += r[key]["cat_err"][c]
    u = len(rows) or 1
    return {"wer": 100 * err / n, "wer_l": 100 * errl / n, "cser": 100 * crit / u, "exact": 100 * exact / u,
            "cat": {c: (100 * cat_e[c] / cat_t[c], cat_t[c]) for c in cat_t if cat_t[c]}}


if __name__ == "__main__":
    main()
