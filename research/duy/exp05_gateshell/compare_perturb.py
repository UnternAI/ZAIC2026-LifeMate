from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import gs_common
from gs_common import OUTPUTS, holdout0_ids

from compare_ab import boot, compare, mean

ASK = "sys.ask_missing_info"
HOOK = "h3_perturb"


def load_rows(x: str) -> tuple[dict, Path]:
    cands = [Path(x)] if x.endswith(".jsonl") else [OUTPUTS / f"duy_exp05_train_{x}_rows.jsonl",
                                                    OUTPUTS / f"duy_exp05_train_ab_{x}_rows.jsonl"]
    for p in cands:
        if p.exists():
            return {r["id"]: r for r in map(json.loads, open(p, encoding="utf-8"))}, p
    raise FileNotFoundError(f"no rows for {x!r}: tried {[str(c) for c in cands]}")


def canon(c: dict) -> str:
    return json.dumps([c["name"], c.get("arguments") or {}], sort_keys=True, ensure_ascii=False)


def calls(r: dict) -> list[str]:
    return [canon(c) for c in r.get("pred") or []]


def first_tool(r: dict):
    p = r.get("pred") or []
    return p[0]["name"] if p else None


def flips(base: dict, other: dict, ids: list[str]) -> dict[str, list[int]]:

    out = {"first": [], "first_tool": [], "seq": [], "set": []}
    for i in ids:
        a, b = calls(base[i]), calls(other[i])
        out["first"].append(int((a[0] if a else None) != (b[0] if b else None)))
        out["first_tool"].append(int(first_tool(base[i]) != first_tool(other[i])))
        out["seq"].append(int(a != b))
        out["set"].append(int(Counter(a) != Counter(b)))
    return out


def report_of(r: dict) -> dict:
    return ((r.get("gs") or {}).get("hook_reports") or {}).get(HOOK) or {}


def ir_stats(rows: list[dict]) -> dict:
    reps = [report_of(r) for r in rows]
    calls_c = sum((Counter(x.get("calls") or {}) for x in reps), Counter())
    ask_c = sum((Counter(x.get("ask_target") or {}) for x in reps), Counter())
    ren = sum(x.get("n_renamed", 0) for x in reps)
    tools = sum(x.get("n_tools", 0) for x in reps)
    with_new_or_old = [x for x in reps if (x.get("calls") or {}).get("new", 0) + (x.get("calls") or {}).get("old", 0)]
    renamed_calls = calls_c.get("new", 0) + calls_c.get("old", 0)
    asks = ask_c.get("new", 0) + ask_c.get("old", 0)
    is_rename = bool(ren)
    return {
        "calls": dict(calls_c), "ask_target": dict(ask_c),
        "coverage": round(ren / tools, 3) if tools else None,
        "ir_call": round(calls_c.get("old", 0) / renamed_calls, 4) if is_rename and renamed_calls else None,
        "ir_sample": (round(sum((x.get("calls") or {}).get("old", 0) > 0 for x in with_new_or_old) / len(with_new_or_old), 4)
                      if is_rename and with_new_or_old else None),
        "ir_ask": round(ask_c.get("old", 0) / asks, 4) if is_rename and asks else None,
        "samples_with_old": sum((x.get("calls") or {}).get("old", 0) > 0 for x in reps),
        "moved_tools_mean": round(sum(x.get("n_moved_tools", 0) for x in reps) / max(len(reps), 1), 2),
        "moved_params_mean": round(sum(x.get("n_moved_params", 0) for x in reps) / max(len(reps), 1), 2),
        "installed": sum(bool(x) and x.get("installed", True) for x in reps),
    }


def sd(xs: list[float]) -> float:
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / max(len(xs) - 1, 1))


def pct(xs: list[int]) -> float:
    return 100 * sum(xs) / len(xs) if xs else float("nan")


def arm_columns(base: dict, arm: dict, ids: list[str], floor: dict | None) -> dict:
    d = [arm[i]["score"] - base[i]["score"] for i in ids]
    lo, hi, p = boot(d)
    fl = flips(base, arm, ids)
    c = compare({i: base[i] for i in ids}, {i: arm[i] for i in ids})
    rows = [arm[i] for i in ids]
    reps = [report_of(r) for r in rows]
    perturbed = [bool(x.get("changed")) for x in reps]
    flipped = [i for i, f in zip(range(len(ids)), fl["first"]) if f]
    n = len(ids)
    out = {
        "n": n, "perturbed": sum(perturbed), "mode": next((x["mode"] for x in reps if x.get("mode")), None),
        "seed": next((x["seed"] for x in reps if "seed" in x), None),
        "old_names": next((x["old_names"] for x in reps if x.get("old_names")), None),
        "flip1": round(pct(fl["first"]), 2), "flip1_tool": round(pct(fl["first_tool"]), 2),
        "flip_seq": round(pct(fl["seq"]), 2), "flip_set": round(pct(fl["set"]), 2),
        "flip1_perturbed_only": round(pct([f for f, q in zip(fl["first"], perturbed) if q]), 2),
        "flip1_by_behaviour": {b: round(pct([f for f, i in zip(fl["first"], ids) if base[i]["behaviour"] == b]), 2)
                               for b in ("act", "ask", "empty")},
        "score_base": round(c["base"]["score"], 2), "score": round(c["arm"]["score"], 2), "delta": c["delta"],
        "ci95": c["ci95"], "p_gt0": c["p_delta_gt_0"],
        "act_delta": c["act_delta"], "ask_delta": round(c["arm"]["ask"] - c["base"]["ask"], 2),
        "empty_delta": round(c["arm"]["empty"] - c["base"]["empty"], 2),
        "seen_delta": round(c["arm"]["seen"] - c["base"]["seen"], 2),
        "unseen_delta": round(c["arm"]["unseen"] - c["base"]["unseen"], 2),
        "better_worse_same": [c["changed"]["better"], c["changed"]["worse"], c["changed"]["same"]],
        "sd_diff": round(sd(d), 4), "mde80": round(2.8 * sd(d) / math.sqrt(n) * 100, 2),
        "d_flipped": round(100 * sum(d[k] for k in flipped) / n, 2),
        "d_unflipped": round(100 * sum(d[k] for k in range(n) if k not in set(flipped)) / n, 2),
        "per_flip": round(100 * sum(d[k] for k in flipped) / len(flipped), 2) if flipped else None,
        "blocked_base": c["base"]["blocked"], "blocked_arm": c["arm"]["blocked"],
        "llm_error_samples": c["arm"]["llm_error_samples"], "pred_calls_delta": c["arm"]["pred_calls"] - c["base"]["pred_calls"],
        "ir": ir_stats(rows),
        "_flip_first": fl["first"], "_d": d,
    }
    if floor is not None:
        ex = [a - b for a, b in zip(fl["first"], floor["first"])]
        elo, ehi, _ = boot(ex)
        out["floor1"] = round(pct(floor["first"]), 2)
        out["excess1"] = round(pct(ex), 2)
        out["excess1_ci95"] = [round(elo, 2), round(ehi, 2)]
        out["floor_seq"] = round(pct(floor["seq"]), 2)
    return out


def pool(cols: list[dict], ids: list[str]) -> dict:

    k, n = len(cols), len(ids)
    d = [sum(c["_d"][j] for c in cols) / k for j in range(n)]
    lo, hi, p = boot(d)
    both = [int(all(c["_flip_first"][j] for c in cols)) for j in range(n)]
    anyf = [int(any(c["_flip_first"][j] for c in cols)) for j in range(n)]
    out = {"seeds": [c["seed"] for c in cols], "delta": round(mean(d), 2), "ci95": [round(lo, 2), round(hi, 2)],
           "p_gt0": round(p, 3), "flip1_mean": round(sum(c["flip1"] for c in cols) / k, 2),
           "flip1_any": round(pct(anyf), 2), "flip1_both": round(pct(both), 2)}
    if all("excess1" in c for c in cols):
        out["excess1_mean"] = round(sum(c["excess1"] for c in cols) / k, 2)
    return out


def compute(base: dict, arms: dict[str, dict], aa: dict | None = None, allow_holdout: bool = False) -> dict:
    ids = sorted(base)
    for t, r in arms.items():
        assert set(r) == set(base), f"{t}: different ids than BASE ({len(set(r) ^ set(base))} not shared)"
    if aa is not None:
        assert set(aa) == set(base), "AA: different ids than BASE"
    hold = set(holdout0_ids())
    assert allow_holdout or not hold & set(ids), f"{len(hold & set(ids))} holdout_0 ids: H3 runs on dev ids only"
    floor = flips(base, aa, ids) if aa is not None else None
    out = {"n": len(ids), "arms": {t: arm_columns(base, r, ids, floor) for t, r in arms.items()}, "pooled": {}}
    if floor is not None:
        d = [aa[i]["score"] - base[i]["score"] for i in ids]
        lo, hi, _ = boot(d)
        out["aa"] = {"flip1": round(pct(floor["first"]), 2), "flip1_tool": round(pct(floor["first_tool"]), 2),
                     "flip_seq": round(pct(floor["seq"]), 2), "flip_set": round(pct(floor["set"]), 2),
                     "delta": round(mean(d), 2), "ci95": [round(lo, 2), round(hi, 2)],
                     "mde80": round(2.8 * sd(d) / math.sqrt(len(ids)) * 100, 2)}
    by_mode = defaultdict(list)
    for t, c in out["arms"].items():
        by_mode[c["mode"]].append(c)
    for m, cols in by_mode.items():
        if len(cols) > 1 and m:
            out["pooled"][m] = pool(cols, ids)
    for c in out["arms"].values():
        c.pop("_flip_first"), c.pop("_d")
    return out


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    w = [max(len(h), *(len(r[k]) for r in rows)) for k, h in enumerate(head)] if rows else [len(h) for h in head]
    line = lambda r: "  ".join(c.rjust(w[k]) if k else c.ljust(w[k]) for k, c in enumerate(r))
    return [line(head), *(line(r) for r in rows)]


def ci(c: list) -> str:
    return f"[{c[0]:+.1f},{c[1]:+.1f}]"


def fmt(out: dict) -> str:
    L = [f"n={out['n']} ids"]
    if "aa" in out:
        a = out["aa"]
        L.append(f"A/A floor (BASE vs AA, both unperturbed): flip1 {a['flip1']}%  flip1_tool {a['flip1_tool']}%  "
                 f"flip_seq {a['flip_seq']}%  flip_set {a['flip_set']}%  delta {a['delta']:+.2f} {ci(a['ci95'])}  "
                 f"mde80 {a['mde80']}")
    arms = out["arms"]
    L += ["", "first-call flip vs BASE (percent of ids)"]
    L += table(["arm", "mode", "seed", "perturbed", "flip1", "floor1", "excess1 [CI]", "flip1_tool", "flip_seq",
                "flip_set", "flip1 act/ask/empty"],
               [[t, str(c["mode"]), str(c["seed"]), str(c["perturbed"]), f"{c['flip1']:.1f}",
                 f"{c['floor1']:.1f}" if "floor1" in c else "-",
                 f"{c['excess1']:+.1f} {ci(c['excess1_ci95'])}" if "excess1" in c else "-",
                 f"{c['flip1_tool']:.1f}", f"{c['flip_seq']:.1f}", f"{c['flip_set']:.1f}",
                 "/".join(f"{c['flip1_by_behaviour'][b]:.0f}" for b in ("act", "ask", "empty"))]
                for t, c in arms.items()])
    L += ["", "score, paired delta vs BASE (points)"]
    L += table(["arm", "score", "delta [CI95]", "P(d>0)", "act", "ask", "empty", "seen", "unseen", "better/worse/same",
                "mde80", "d_flipped", "d_unflipped", "per_flip"],
               [[t, f"{c['score']:.2f}", f"{c['delta']:+.2f} {ci(c['ci95'])}", f"{c['p_gt0']:.2f}",
                 f"{c['act_delta']:+.2f}", f"{c['ask_delta']:+.2f}", f"{c['empty_delta']:+.2f}",
                 f"{c['seen_delta']:+.2f}", f"{c['unseen_delta']:+.2f}", "/".join(map(str, c["better_worse_same"])),
                 f"{c['mde80']:.2f}", f"{c['d_flipped']:+.2f}", f"{c['d_unflipped']:+.2f}",
                 "-" if c["per_flip"] is None else f"{c['per_flip']:+.1f}"] for t, c in arms.items()])
    pc = lambda v: "-" if v is None else f"{100 * v:.1f}"
    L += ["", "IR: calls still using the old name (rename arms) / what changed in the tool block"]
    L += table(["arm", "old_names", "IR_call %", "IR_sample %", "IR_ask %", "calls new/old/same", "samples_with_old",
                "renamed_coverage %", "moved_tools/sample", "moved_params/sample", "blocked_arm"],
               [[t, str(c["old_names"]), pc(c["ir"]["ir_call"]), pc(c["ir"]["ir_sample"]), pc(c["ir"]["ir_ask"]),
                 "/".join(str(c["ir"]["calls"].get(k, 0)) for k in ("new", "old", "same")),
                 str(c["ir"]["samples_with_old"]), pc(c["ir"]["coverage"]), str(c["ir"]["moved_tools_mean"]),
                 str(c["ir"]["moved_params_mean"]), json.dumps(c["blocked_arm"])] for t, c in arms.items()])
    for m, p in out["pooled"].items():
        L.append(f"pooled {m} seeds {p['seeds']}: delta {p['delta']:+.2f} {ci(p['ci95'])} P(d>0) {p['p_gt0']}  flip1 mean "
                 f"{p['flip1_mean']}%  flipped under any seed {p['flip1_any']}%  under every seed {p['flip1_both']}%"
                 + (f"  excess mean {p['excess1_mean']:+.1f}" if "excess1_mean" in p else ""))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="unperturbed reference run (tag or rows path)")
    ap.add_argument("--arm", nargs="+", required=True, help="perturbed runs")
    ap.add_argument("--aa", help="second unperturbed run of the same config: the flip-rate floor")
    ap.add_argument("--json")
    ap.add_argument("--allow-holdout", action="store_true")
    a = ap.parse_args()
    base, pb = load_rows(a.base)
    arms = {t: load_rows(t)[0] for t in a.arm}
    aa = load_rows(a.aa)[0] if a.aa else None
    out = compute(base, arms, aa, a.allow_holdout)
    print(f"BASE {pb.name}")
    print(fmt(out))
    if a.json:
        json.dump(out, open(a.json, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
