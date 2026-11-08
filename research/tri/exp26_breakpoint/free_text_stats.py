from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

from common.env import load_catalog
from common.scoring import _tokens, fuzzy_keys, token_f1
from lifemate.data import load_split
from lifemate.lb_score import _scored, call_match_lb, score_sample_lb


def is_done(v) -> bool:
    return isinstance(v, str) and " ".join(_tokens(v)) == DONE


def overlap(a, b):
    ta, tb = _tokens(a), _tokens(b)
    common = sum(min(ta.count(t), tb.count(t)) for t in set(ta))
    return common / max(1, len(ta)), common / max(1, len(tb))


def non_text_match(p, g, fz) -> bool:

    pa, ga = p.get("arguments") or {}, g.get("arguments") or {}
    return p["name"] == g["name"] and all(k in fz or pa.get(k, object()) == v for k, v in ga.items())


def pair_calls(preds, golds, cat):

    pairs, used = [], set()
    for p in preds:
        fz = fuzzy_keys(cat, p["name"])
        cands = [(j, g) for j, g in enumerate(golds) if j not in used and g["name"] == p["name"]]
        if not cands:
            continue
        def key(item):
            g = item[1]
            f = [token_f1((p.get("arguments") or {}).get(k, ""), v) for k, v in (g.get("arguments") or {}).items() if k in fz]
            return (non_text_match(p, g, fz), sum(f))
        j, g = max(cands, key=key)
        used.add(j)
        pairs.append((p, g))
    return pairs


if __name__ == "__main__":
    main()
