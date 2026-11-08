from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from common.env import load_catalog, load_samples
from common.scoring import behaviour, gold_hash, score_sample

ASK = "sys.ask_missing_info"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--ids", type=Path, default=REPO / "configs" / "holdout_0.txt")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    cat = load_catalog("train")
    ids = [l.strip() for l in open(a.ids) if l.strip()]
    samples = {s["id"]: s for s in load_samples("train") if s["id"] in set(ids)}
    preds = {r["id"]: r for r in map(json.loads, open(a.pred, encoding="utf-8"))}
    sc = lambda cs: [c for c in cs if c["name"] == ASK or (cat.get(c["name"]) or {}).get("kind") == "write"]
    rows, agg = [], collections.defaultdict(list)
    for i in ids:
        s, p = samples[i], preds[i]
        g = s["label"]["tool_calls"]
        gh = gold_hash("train", s)
        full = score_sample(p["tool_calls"], p["state_hash"], g, gh, cat)
        if sc(g):
            lb = score_sample(sc(p["tool_calls"]), p["state_hash"], sc(g), gh, cat)
        elif g:
            lb = float(bool(p["tool_calls"]) and p["state_hash"] == gh)
        else:
            lb = full
        b = behaviour(g)
        rows.append({"id": i, "behaviour": b, "full": full, "lb": lb})
        agg["all"].append((full, lb))
        agg[b].append((full, lb))
    mean = lambda xs, k: round(100 * sum(x[k] for x in xs) / len(xs), 2)
    rep = {k: {"n": len(v), "full": mean(v, 0), "lb": mean(v, 1)} for k, v in agg.items()}
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
