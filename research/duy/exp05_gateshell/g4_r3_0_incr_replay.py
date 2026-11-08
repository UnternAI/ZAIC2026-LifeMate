from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import gs_common


FLAG = "--g4-r3-0-read-minimal"
HOOK = "g4_r3_0_read_minimal"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--frozen", default=FROZEN)
    ap.add_argument("--flag", default=FLAG)
    ap.add_argument("--modules", default=MODULES)
    ap.add_argument("--hook", default=HOOK)
    ap.add_argument("--degrade", default="none", choices=DEGRADES)
    ap.add_argument("--aggregate-only", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    base_replay.patch_samples(a.degrade)
    frozen, flag = a.frozen.split(), a.flag.split()
    results = [base_replay.one_file(p, frozen, flag, a.modules, a.hook) for p in a.rows]
    tot = Counter()
    for r in results:
        print(f"{r['file']:44s} n={r['n']:3d} base {r['base']:6.2f}  incremental {r['delta']:+.3f}  "
              f"better {len(r['better'])} worse {len(r['worse'])}  fires {r['fires']}")
        if (a.show or r["worse"]) and not a.aggregate_only:
            for x in r["detail"]:
                print("     ", x["id"], x["effect"], f"delta {x['delta']:+.3f}", x["name"], x["before"], "->", x["after"],
                      "| gold", [c.get("arguments") for c in x["gold"]], "|", x["text"][:99])
        tot["n"] += r["n"]
        tot["better"] += len(r["better"])
        tot["worse"] += len(r["worse"])
        tot["sum_delta"] += r["sum_delta"]
        for k, v in r["fires"].items():
            tot[k] += v
        tot["fire_samples"] += len({x["id"] for x in r["detail"]})
    print(f"TOTAL degrade={a.degrade} files={len(results)} n={tot['n']} incremental_mean_per_file "
          f"{sum(r['delta'] for r in results) / len(results):+.3f} incremental_sum_over_files "
          f"{sum(r['delta'] for r in results):+.3f} better {tot['better']} worse {tot['worse']} "
          f"fire_samples {tot['fire_samples']} fires { {k: v for k, v in tot.items() if k.startswith(a.hook)} }")
    if not a.aggregate_only:
        by_tool = Counter()
        for r in results:
            for x in r["detail"]:
                dropped = ",".join(sorted(set(x["before"] or {}) - set(x["after"] or {})))
                by_tool[(x["name"], dropped, x["effect"])] += 1
        for (tool, dropped, eff), n in sorted(by_tool.items()):
            print(f"  by tool: {tool:30s} dropped [{dropped}] {eff:8s} x{n}")
    if a.out:
        slim = [{k: v for k, v in r.items() if not (a.aggregate_only and k in ("better", "worse", "detail"))}
                for r in results]
        Path(a.out).write_text(json.dumps(slim, ensure_ascii=False, indent=1, default=str))


if __name__ == "__main__":
    main()
