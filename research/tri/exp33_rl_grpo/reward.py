from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[0] / "src")]


class RewardFn:


    def __init__(self, split: str = "train", lam: float = 0.0):
        from common.env import load_catalog, load_samples
        self.split, self.lam = split, lam
        self.catalog = load_catalog(split)
        self.samples = {s["id"]: s for s in load_samples(split)}
        self._gold_hash: dict[str, str] = {}

    def gold(self, sid: str) -> tuple[list, str]:
        from common.scoring import gold_hash
        if sid not in self._gold_hash:
            self._gold_hash[sid] = gold_hash(self.split, self.samples[sid])
        return self.samples[sid]["label"]["tool_calls"], self._gold_hash[sid]

    def score(self, sid: str, pred_calls: list, pred_hash: str | None) -> float:

        from lifemate.lb_score import score_sample_lb
        gc, gh = self.gold(sid)
        return score_sample_lb(pred_calls, pred_hash, gc, gh, self.catalog)

    def __call__(self, row: dict) -> dict:

        s = self.score(row["id"], row["tool_calls"], row["state_hash"])
        forced = row.get("budget_forced", 0) > 0
        return {"id": row["id"], "score": s, "forced": forced, "reward": s - self.lam * forced}


if __name__ == "__main__":
    main()
