from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path


def _scored(c, catalog):
    return c.get("name") == "sys.ask_missing_info" or catalog.get(c.get("name"), {}).get("kind") == "write"


def call_match_lb(p, g, catalog, token_f1, fuzzy_keys):
    if p.get("name") != g.get("name"):
        return False
    fz = fuzzy_keys(catalog, g["name"])
    pa = p.get("arguments") or {}
    for k, gv in (g.get("arguments") or {}).items():
        if k in fz:
            pv = pa.get(k)
            if pv is None or token_f1(pv, gv) <= 0.6:
                return False
        elif pa.get(k, object()) != gv:
            return False
    return True


def score_sample_lb(pred_calls, pred_hash, gold_calls, gold_hash, catalog) -> float:
    from common.scoring import fuzzy_keys, token_f1
    gs = [c for c in gold_calls if _scored(c, catalog)]
    ps = [c for c in pred_calls if _scored(c, catalog)]
    if not gs:
        return float(not ps and pred_hash == gold_hash)
    if pred_hash != gold_hash:
        return 0.0
    used, m = set(), 0
    for p in ps:
        for j, g in enumerate(gs):
            if j not in used and call_match_lb(p, g, catalog, token_f1, fuzzy_keys):
                used.add(j)
                m += 1
                break
    if not m:
        return 0.0
    pr, rc = m / len(ps), m / len(gs)
    return 2 * pr * rc / (pr + rc)


def evaluate_lb(split: str, preds: dict, ids=None, golden: dict | None = None) -> dict:
    from common.env import load_catalog, load_samples
    from common.scoring import behaviour, gold_hash
    cat = load_catalog(split)
    rows, groups = [], defaultdict(list)
    if golden is not None:
        src = [(i, g["tool_calls"], g["state_hash"]) for i, g in golden.items()]
    else:
        src = [(s["id"], s["label"]["tool_calls"], gold_hash(split, s)) for s in load_samples(split) if ids is None or s["id"] in ids]
    for i, gc, gh in src:
        p = preds.get(i, {"tool_calls": [], "state_hash": None})
        sc = score_sample_lb(p["tool_calls"], p["state_hash"], gc, gh, cat)
        b = behaviour(gc)
        rows.append({"id": i, "behaviour": b, "score": sc})
        groups[b].append(sc)
    mean = lambda xs: 100 * sum(xs) / len(xs) if xs else 0.0
    return {"rule": "leaderboard", "n": len(rows), "score": mean([r["score"] for r in rows]),
            "by_behaviour": {k: {"n": len(v), "score": mean(v)} for k, v in sorted(groups.items())}, "rows": rows}


if __name__ == "__main__":
    main()
