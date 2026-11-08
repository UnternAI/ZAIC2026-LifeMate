from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def run(pred_path: str, ids: set[str]):
    from lifemate.lb_score import evaluate_lb
    pred = {r["id"]: r for r in map(json.loads, filter(str.strip, open(pred_path, encoding="utf-8")))}
    return {r["id"]: r for r in evaluate_lb("train", pred, ids)["rows"]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("pred")
    ap.add_argument("--ids", default=str(REPO / "configs" / "holdout_0.txt"))
    ap.add_argument("--base")
    a = ap.parse_args()
    ids = {l.strip() for l in open(a.ids, encoding="utf-8") if l.strip()}
    new = run(a.pred, ids)
    print(summary(new))
    if a.base:
        import numpy as np
        base = run(a.base, ids)
        order = sorted(set(new) & set(base))
        d = np.array([new[i]["score"] - base[i]["score"] for i in order])
        rng = np.random.default_rng(0)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        print(f"paired vs base: delta {100 * d.mean():+.2f}  CI95 [{100 * np.percentile(bs, 2.5):+.2f}, "
              f"{100 * np.percentile(bs, 97.5):+.2f}]  up {int((d > 1e-9).sum())} / down {int((d < -1e-9).sum())}  "
              f"(base: {summary(base)})")


if __name__ == "__main__":
    main()
