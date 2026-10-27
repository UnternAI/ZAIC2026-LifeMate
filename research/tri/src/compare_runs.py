from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
from common.scoring import score_sample
from lifemate.data import import_tool_env, load_catalog, load_jsonl, load_split


def behaviour(calls) -> str:
    if not calls:
        return "empty"
    return "ask" if any(c["name"] == "sys.ask_missing_info" for c in calls) else "act"


def target_apps(calls) -> set[str]:
    apps = {c["name"].split(".")[0] for c in calls if c["name"].split(".")[0] != "sys"}
    apps.update(c.get("arguments", {}).get("tool_name", "").split(".")[0]
                for c in calls if c["name"] == "sys.ask_missing_info")
    return apps - {""}


def per_sample_scores(root: Path, preds: dict, ids: list[str], gold: dict, gold_hash: dict, catalog: dict) -> dict:
    out = {}
    for i in ids:
        p = preds.get(i)

        out[i] = (score_sample(p["tool_calls"], p["state_hash"], gold[i]["label"]["tool_calls"], gold_hash[i], catalog)
                  if p is not None else 0.0)
    return out


def bootstrap(diffs: list[float], n_boot: int, seed: int) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    if not n or n_boot < 40:
        raise ValueError("bootstrap requires nonempty differences and at least 40 resamples")
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return sum(diffs) / n, means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1]


if __name__ == "__main__":
    main()
