from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

import gs_common
from gs_common import HERE, OUTPUTS, holdout0_ids


PY = sys.executable
TURN_GATES = {"dup-ask"}
IMPLIES: dict[str, list[str]] = {}


def flags_for(gate: str) -> list[str]:
    return [f"--gate-{g}" for g in IMPLIES.get(gate, []) + [gate]]


AUDIT_DIR = OUTPUTS / "gates_audit"


def _fake_gate(sample, catalog):
    from lifemate import catalog_tools

    class _G:
        pass

    g = _G()
    g.catalog = {t.name: t for t in catalog_tools(sample, catalog, None)}
    return g


def turn_collapse(gate_name: str, g, tl, calls, sample):
    import gates
    text = gates.request_text(sample)
    if gates.PLURAL_CUE.search(text) or gates.RETRACT_CUE.search(text):
        return None
    return gates.collapse_dups(g, tl, calls, text, gates.context_text(sample))


def dev_table(gates: list[str], rows_path=DEV_ROWS) -> list[dict]:
    rows = [json.loads(l) for l in open(rows_path)]
    base = dev_replay([], rows)
    orig = {r["id"]: r["score"] for r in rows}
    drift = sum(abs(base["scores"][i] - orig[i]) > 1e-6 for i in orig)
    print(f"dev baseline replay: mean {100 * sum(base['scores'].values()) / len(rows):.2f} "
          f"(rows file {100 * sum(orig.values()) / len(rows):.2f}); {drift} samples differ from the model run")
    out = []
    for g in gates:
        r = dev_replay_turn(g, rows) if g in TURN_GATES else dev_replay(flags_for(g), rows)
        better = [i for i in r["scores"] if r["scores"][i] > base["scores"][i] + 1e-6]
        worse = [i for i in r["scores"] if r["scores"][i] < base["scores"][i] - 1e-6]
        out.append({"gate": g, "fires": {k: v for k, v in r["fires"].items() if ":" in k and k.split(":")[1] in
                                         ("fix", "BREAK", "neutral", "blocked-unmatched", "BLOCKED-GOLD-MATCH", "turn")},
                    "n_fire_samples": len({d["id"] for d in r["detail"]}),
                    "better": len(better), "worse": len(worse),
                    "delta_mean": round(100 * (sum(r["scores"].values()) - sum(base["scores"].values())) / len(rows), 3),
                    "worse_ids": worse, "detail": r["detail"]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["gold", "dev", "all", "replay"])
    ap.add_argument("--gates", default=",".join(GATES))
    ap.add_argument("--show", action="store_true", help="dev: print every fire")
    ap.add_argument("--out", help="also write the tables as JSON")
    ap.add_argument("--rows", default=str(DEV_ROWS), help="dev/replay: model rows to replay (non-holdout ids only)")
    ap.add_argument("--flags", default="", help="replay: hook flags to turn on (space separated), e.g. '--gate2-x'")
    ap.add_argument("--modules", default="gates", help="replay: extra module files to load (comma list)")
    a = ap.parse_args()
    if a.mode == "replay":
        rows = [json.loads(l) for l in open(a.rows)]
        base = dev_replay([], rows, a.modules)
        arm = dev_replay(a.flags.split(), rows, a.modules)
        d = {i: arm["scores"][i] - base["scores"][i] for i in base["scores"]}
        print(f"replay {a.flags!r} on {Path(a.rows).name}: n={len(rows)} base {100 * sum(base['scores'].values()) / len(rows):.2f} "
              f"delta {100 * sum(d.values()) / len(rows):+.3f} better {sum(x > 1e-6 for x in d.values())} "
              f"worse {sum(x < -1e-6 for x in d.values())} fires {arm['fires']}")
        if a.out:
            json.dump({"base": base["scores"], "arm": arm["scores"], "fires": arm["fires"], "detail": arm["detail"]},
                      open(a.out, "w"), ensure_ascii=False, indent=1)
        return
    gates = a.gates.split(",")
    result: dict = {}
    if a.mode in ("gold", "all"):
        print("== gold replay (a change = gold call rewritten/blocked); limit 0.5% on non-holdout")
        result["gold"] = gold_table(gates)
        for r in result["gold"]:
            print(f"{r['gate']:18s} hold {r['hold']['changed']:3d}/{r['hold']['gold_calls']} score {r['hold']['score']} | "
                  f"non-hold {r['non']['changed']:3d}/{r['non']['gold_calls']} = {r['non']['pct']}% score {r['non']['score']} | "
                  f"all {r['all']['changed']:3d} score {r['all']['score']}")
    if a.mode in ("dev", "all"):
        print("== dev rows (static replay of the model's final calls)")
        result["dev"] = dev_table(gates, a.rows)
        for r in result["dev"]:
            print(f"{r['gate']:18s} fires {r['fires']} samples {r['n_fire_samples']} better {r['better']} "
                  f"worse {r['worse']} delta_mean {r['delta_mean']:+.3f}")
            if a.show:
                for d in r["detail"]:
                    print("    ", json.dumps(d, ensure_ascii=False)[:400])
    if a.out:
        Path(a.out).write_text(json.dumps(result, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
