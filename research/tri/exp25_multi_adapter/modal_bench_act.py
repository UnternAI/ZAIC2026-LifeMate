import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


HERE = Path(__file__).resolve().parent


BASE = "unsloth/Qwen3.5-4B"


def aggregate(rows, base_rows, gold, train_apps):
    import numpy as np
    from collections import Counter
    score = {r["id"]: r["score"] for r in rows}
    base = {r["id"]: r["score"] for r in base_rows}
    ids = sorted(score)
    apps = {i: {c["name"].split(".")[0] for c in gold[i]["tool_calls"]} | {str((c.get("arguments") or {}).get("tool_name", "sys")).split(".")[0] for c in gold[i]["tool_calls"] if c["name"].startswith("sys.")} for i in ids}
    unseen = [i for i in ids if (apps[i] - {"sys"}) - train_apps]
    seen = [i for i in ids if i not in set(unseen)]
    beh = Counter(r["behaviour"] for r in rows)
    mean = lambda g: round(100 * float(np.mean([score[i] for i in g])), 2) if g else None
    d = np.array([score[i] - base[i] for i in ids])
    rng = np.random.default_rng(0)
    boot = [100 * d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return {"score": mean(ids), "app_da_co": mean(seen), "app_moi": mean(unseen), "n_app_moi": len(unseen),
            "theo_hanh_vi": {b: mean([r["id"] for r in rows if r["behaviour"] == b]) for b in beh},
            "delta_so_voi_log": round(float(100 * d.mean()), 2), "ci95": [round(float(np.percentile(boot, 2.5)), 2), round(float(np.percentile(boot, 97.5)), 2)],
            "n_thang": int((d > 0).sum()), "n_thua": int((d < 0).sum())}


def _with_rules(flags: list, rules: str | None) -> list:

    if not rules:
        return list(flags)
    out, skip = [], False
    for f in flags:
        if skip:
            skip = False
            continue
        if f == "--rules":
            skip = True
            continue
        out.append(f)
    return out + ["--rules", rules]
