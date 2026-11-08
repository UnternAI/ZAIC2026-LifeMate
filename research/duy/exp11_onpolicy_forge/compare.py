from __future__ import annotations

import argparse
import collections
import json
import random
from pathlib import Path

WATCH = ["missing_write", "extra_write", "wrong_tool", "value_error", "ask_instead_of_act", "act_instead_of_ask",
         "ask_wrong", "empty_instead", "acted_on_empty"]


def load(p: Path) -> dict:
    return {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}


def boot(d: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float]:
    rng, k, ms = random.Random(seed), len(d), []
    for _ in range(n):
        ms.append(sum(d[rng.randrange(k)] for _ in range(k)) / k)
    ms.sort()
    return ms[int(0.025 * n)], ms[int(0.975 * n) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--new", type=Path, required=True)
    ap.add_argument("--ids", type=Path)
    a = ap.parse_args()
    b, n = load(a.base), load(a.new)
    ids = sorted(set(b) & set(n))
    if a.ids:
        want = {l.strip() for l in open(a.ids) if l.strip()}
        if want - set(ids):
            raise SystemExit(f"{len(want - set(ids))} requested ids missing from a run")
        ids = sorted(want)
    d = [100 * (n[i]["lb"] - b[i]["lb"]) for i in ids]
    lo, hi = boot(d)
    out = {"n": len(ids), "base": round(100 * sum(b[i]["lb"] for i in ids) / len(ids), 2),
           "new": round(100 * sum(n[i]["lb"] for i in ids) / len(ids), 2),
           "delta": round(sum(d) / len(d), 2), "ci95": [round(lo, 2), round(hi, 2)],
           "wins": sum(x > 1e-9 for x in d), "losses": sum(x < -1e-9 for x in d), "by_behaviour": {}}
    for beh in ("act", "ask", "empty"):
        s = [i for i in ids if b[i]["behaviour"] == beh]
        if s:
            out["by_behaviour"][beh] = {"n": len(s), "base": round(100 * sum(b[i]["lb"] for i in s) / len(s), 2),
                                        "new": round(100 * sum(n[i]["lb"] for i in s) / len(s), 2)}
    cb = collections.Counter(b[i]["class"] for i in ids)
    cn = collections.Counter(n[i]["class"] for i in ids)
    out["classes"] = {c: [cb[c], cn[c]] for c in WATCH if cb[c] or cn[c]}
    out["budget_forced"] = [sum(bool(b[i].get("budget_forced")) for i in ids), sum(bool(n[i].get("budget_forced")) for i in ids)]
    rule = {
        "total_up": out["delta"] > 0 and lo > -1,
        "no_behaviour_drop_gt3": all(v["new"] - v["base"] >= -3 for v in out["by_behaviour"].values()),
        "no_more_over_ask": cn["ask_instead_of_act"] <= cb["ask_instead_of_act"],
        "no_more_acted_on_empty": cn["acted_on_empty"] <= cb["acted_on_empty"],
    }
    out["keep_rule"] = {**rule, "KEEP": all(rule.values())}
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
