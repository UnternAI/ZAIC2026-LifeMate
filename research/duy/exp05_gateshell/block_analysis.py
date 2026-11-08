from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import gs_common
from gs_common import OUTPUTS, holdout0_ids

from compare_ab import boot, compare, mean

ASK = "sys.ask_missing_info"
TARGET = ("reread", "reread_subset")

QWEN = "qwen3.5-4b"

MDE_SD_FACTOR = 2.8


def canon(a) -> str:
    return json.dumps(a, ensure_ascii=False, sort_keys=True)


def kind_of(why: str) -> str:
    return why.split(":")[0]


def read_ids(p: Path) -> list[str]:
    return open(p).read().split()


def rows_of(path: Path, drop_holdout: bool = True) -> dict[str, dict]:
    hold = set(holdout0_ids()) if drop_holdout else set()
    rows = (json.loads(l) for l in open(path, encoding="utf-8"))
    return {r["id"]: r for r in rows if r["id"] not in hold}


def intercepts(row: dict, kinds=None) -> list[tuple[str, str, str]]:
    return [(kind_of(c["why"]), c["name"], canon(c["arguments"])) for c in row.get("blocked_calls") or []
            if kinds is None or kind_of(c["why"]) in kinds]


def repeat_counts(seq: list) -> dict:

    seen, rep, by_kind = Counter(), 0, Counter()
    for k, name, args in seq:
        if seen[(name, args)]:
            rep += 1
            by_kind[k] += 1
        seen[(name, args)] += 1
    return {"n": len(seq), "rep": rep, "first": len(seen), "first_back": sum(v > 1 for v in seen.values()),
            "rep_by_kind": dict(by_kind), "n_by_kind": dict(Counter(k for k, _, _ in seq))}


def pool(per_episode: list[dict]) -> dict:
    t = Counter()
    for d in per_episode:
        for k in ("n", "rep", "first", "first_back"):
            t[k] += d[k]
    nk, rk = Counter(), Counter()
    for d in per_episode:
        nk.update(d["n_by_kind"])
        rk.update(d["rep_by_kind"])
    return {"intercepted": t["n"], "repeats": t["rep"], "rate": round(100 * t["rep"] / t["n"], 1) if t["n"] else None,
            "distinct": t["first"], "distinct_back": t["first_back"],
            "rate_first": round(100 * t["first_back"] / t["first"], 1) if t["first"] else None,
            "by_kind": {k: {"n": nk[k], "repeats": rk[k], "rate": round(100 * rk[k] / nk[k], 1)} for k in sorted(nk)}}


def decision(rows: list[dict]) -> float:
    rec = {}
    for cls in ("act", "ask"):
        sub = [r for r in rows if r["behaviour"] == cls]
        if not sub:
            continue
        ok = 0
        for r in sub:
            has_ask = any(c["name"] == ASK for c in r["pred"])
            ok += (has_ask if cls == "ask" else (bool(r["pred"]) and not has_ask))
        rec[cls] = ok / len(sub)
    return 100 * sum(rec.values()) / len(rec) if rec else float("nan")


def fired(r: dict) -> int:
    return ((r.get("gs") or {}).get("fires") or {}).get("block_reply:reply", 0)


def paired_ci(d: list[float]) -> tuple[float, float, float]:
    if not d:
        return float("nan"), float("nan"), float("nan")
    lo, hi, p = boot(d)
    return 100 * sum(d) / len(d), lo, hi


def rate_diff_ci(base: list[dict], arm: list[dict], n: int = 5000) -> tuple[float, float, float]:

    rng, ds = random.Random(0), []
    k = len(base)
    for _ in range(n):
        idx = [rng.randrange(k) for _ in range(k)]
        bn, br = sum(base[i]["n"] for i in idx), sum(base[i]["rep"] for i in idx)
        an, ar = sum(arm[i]["n"] for i in idx), sum(arm[i]["rep"] for i in idx)
        if bn and an:
            ds.append(100 * ar / an - 100 * br / bn)
    ds.sort()
    if not ds:
        return float("nan"), float("nan"), float("nan")
    bn, br = sum(d["n"] for d in base), sum(d["rep"] for d in base)
    an, ar = sum(d["n"] for d in arm), sum(d["rep"] for d in arm)
    pt = (100 * ar / an if an else float("nan")) - (100 * br / bn if bn else float("nan"))
    return pt, ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds)) - 1]


def cmd_compare(a):
    c = compare_runs(a.base, a.arm, Path(a.ids))
    show(c)
    if a.json:
        json.dump(c, open(a.json, "w"), indent=1)


def cmd_regress(a):
    base, arm = rows_of(resolve(a.base)), rows_of(resolve(a.arm))
    ids = sorted(set(base) & set(arm))
    d = [arm[i]["score"] - base[i]["score"] for i in ids]
    sd = 100 * math.sqrt(sum((x - sum(d) / len(d)) ** 2 for x in d) / (len(d) - 1))
    mde = MDE_SD_FACTOR * sd / math.sqrt(len(d))
    m, lo, hi = paired_ci(d)
    c = compare(base, arm)
    print(f"{a.arm} vs {a.base}: n={len(ids)} {c['base']['score']:.2f} -> {c['arm']['score']:.2f} delta {m:+.2f} "
          f"CI95 [{lo:+.2f}, {hi:+.2f}]  SD of paired diff {sd:.1f}  MDE80 {mde:.2f}  changed {c['changed']}  "
          f"act {c['act_delta']:+.2f}  recoveries/llm errors {c['arm']['llm_error_samples']}")
    print(f"regression rule: delta >= -MDE80 ({-mde:.2f})  ->  {'PASS' if m >= -mde else 'FAIL'}")


if __name__ == "__main__":
    main()
