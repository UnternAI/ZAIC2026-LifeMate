from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict

ASK = "sys.ask_missing_info"
CLASSES = ("act", "ask", "empty")
EPS = 1e-9
NORMAL_TERMINATION = frozenset({None, "user_stop", "agent_stop", "stop_tool"})
KIND_ORDER = ("read", "write", "meta", "unknown")
TYPE_ORDER = ("same_names_wrong_args", "decision", "extra_calls", "mixed_missing_extra", "early_stop")
Z80 = 2.8


def kinds_from_catalog(catalog: dict) -> dict[str, str]:

    return {n: t.get("kind", "unknown") for n, t in catalog.items()}


def pred_class(calls) -> str:
    if not calls:
        return "empty"
    return "ask" if any(c.get("name") == ASK for c in calls) else "act"


def gold_class(r: dict) -> str:
    return r.get("behaviour") or pred_class(r.get("gold"))


def perfect(r: dict) -> bool:
    return r["score"] >= 1 - EPS


def pct(a: float, b: float):
    return 100.0 * a / b if b else None


def mean_pct(xs):
    xs = list(xs)
    return 100.0 * sum(xs) / len(xs) if xs else None


def sd(xs, ddof: int = 1):
    xs = list(xs)
    if len(xs) <= ddof:
        return float("nan")
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - ddof))


def mde80(sd_points: float, n: int) -> float:
    return Z80 * sd_points / math.sqrt(n) if n else float("nan")


def call_key(c: dict) -> str:
    return json.dumps([c.get("name"), c.get("arguments") or {}], sort_keys=True, ensure_ascii=False)


def names(calls) -> Counter:
    return Counter(c.get("name") for c in calls or [])


def kind_label(counter: Counter, kinds: dict) -> str:
    ks = {kinds.get(n, "unknown") for n in counter}
    return "+".join(sorted(ks, key=lambda k: KIND_ORDER.index(k) if k in KIND_ORDER else len(KIND_ORDER)))


def cut_reason(r: dict):

    led = (r.get("gs") or {}).get("ledger") or {}
    calls = led.get("calls") or []
    term = r.get("termination")
    if r.get("llm_errors"):
        return "llm_error"
    if led.get("stop"):
        return "budget_stop"
    if term not in NORMAL_TERMINATION:
        return "deadline" if term == "timeout" else str(term)
    if (calls and calls[-1].get("finish") == "length") or (not calls and r.get("truncated")):
        return "length"
    if (r.get("blocked") or {}).get("bad_json") and len(r.get("pred") or []) < len(r.get("gold") or []):
        return "unparseable"
    return None


def cut_loss(r: dict):

    why = cut_reason(r)
    if why and not perfect(r) and len(r.get("pred") or []) < len(r.get("gold") or []):
        return why
    return None


def class_hits(rows: dict, ids) -> tuple[list, list]:

    g, h = [], []
    for i in ids:
        gc = gold_class(rows[i])
        g.append(CLASSES.index(gc))
        h.append(int(pred_class(rows[i]["pred"]) == gc))
    return g, h


def recalls(rows: dict, ids, exclude_cut: bool = False) -> dict:
    out = {}
    for c in CLASSES:
        sel = [i for i in ids if gold_class(rows[i]) == c and not (exclude_cut and cut_loss(rows[i]))]
        out[c] = pct(sum(pred_class(rows[i]["pred"]) == c for i in sel), len(sel))
    return out


def balanced(rec: dict):
    a, k = rec["act"], rec["ask"]
    return None if a is None or k is None else (a + k) / 2


def decision_bal(rows: dict, ids, exclude_cut: bool = False):
    return balanced(recalls(rows, ids, exclude_cut))


def _bal_counts(n_act, k_act, n_ask, k_ask) -> float:
    return 100 * ((k_act / n_act if n_act else 0) + (k_ask / n_ask if n_ask else 0)) / 2


def decision_boot(g: list, ha: list, hb: list, n_boot: int = 2000, seed: int = 0) -> dict:

    rng, m = random.Random(seed), len(g)
    ds = []
    for _ in range(n_boot):
        na = ka = kb = ns = sa = sb = 0
        for _ in range(m):
            j = rng.randrange(m)
            c = g[j]
            if c == 0:
                na += 1
                ka += ha[j]
                kb += hb[j]
            elif c == 1:
                ns += 1
                sa += ha[j]
                sb += hb[j]
        ds.append(_bal_counts(na, kb, ns, sb) - _bal_counts(na, ka, ns, sa))
    ds.sort()
    mean = sum(ds) / n_boot
    s = math.sqrt(sum((x - mean) ** 2 for x in ds) / (n_boot - 1)) if n_boot > 1 else float("nan")
    return {"ci95": [ds[int(0.025 * n_boot)], ds[min(n_boot - 1, int(0.975 * n_boot))]], "sd_boot": s,
            "p_gt0": sum(x > 0 for x in ds) / n_boot, "n_boot": n_boot, "seed": seed}


def paired_decision(base: dict, arm: dict, ids, n_boot: int = 2000, seed: int = 0) -> dict:
    ids = list(ids)
    g, ha = class_hits(base, ids)
    _, hb = class_hits(arm, ids)
    rb, ra = recalls(base, ids), recalls(arm, ids)
    d0, d1 = balanced(rb), balanced(ra)
    out = {"base": d0, "arm": d1, "delta": None if d0 is None or d1 is None else d1 - d0}
    if out["delta"] is not None:
        out |= decision_boot(g, ha, hb, n_boot, seed)
        out["mde80"] = Z80 * out["sd_boot"]
    cb, ca = balanced(recalls(base, ids, True)), balanced(recalls(arm, ids, True))
    out["base_clean"], out["arm_clean"] = cb, ca
    out["recall_base"], out["recall_arm"] = rb, ra
    out["changed_class"] = sum(x != y for x, y in zip(ha, hb))
    return out


def write_on_ask(rows: dict, ids, kinds: dict) -> dict:
    sel = [i for i in ids if gold_class(rows[i]) == "ask"]
    k = sum(any(kinds.get(c.get("name")) == "write" for c in rows[i]["pred"]) for i in sel)
    return {"n_ask": len(sel), "with_write": k, "rate": pct(k, len(sel))}


def class_slack(rows: dict, ids) -> dict:
    out = {}
    for c in CLASSES:
        grp = [rows[i] for i in ids if gold_class(rows[i]) == c]
        right = [r for r in grp if pred_class(r["pred"]) == c]
        out[c] = {"n": len(grp), "n_right": len(right), "gar": pct(len(right), len(grp)),
                  "mean_score": mean_pct(r["score"] for r in grp),
                  "score_given_right": mean_pct(r["score"] for r in right),
                  "perfect_given_right": sum(perfect(r) for r in right),
                  "zero": sum(r["score"] <= EPS for r in grp)}
    return out


def confusion(rows: dict, ids) -> dict:
    ids = list(ids)
    n = len(ids)
    cell = defaultdict(lambda: [0, 0.0, 0.0])
    for i in ids:
        r = rows[i]
        c = cell[(gold_class(r), pred_class(r["pred"]))]
        c[0] += 1
        c[1] += r["score"]
        c[2] += 1 - r["score"]
    return {g: {p: {"n": cell[(g, p)][0], "mean_score": mean_pct([cell[(g, p)][1] / cell[(g, p)][0]]) if cell[(g, p)][0] else None,
                    "pts_lost": 100 * cell[(g, p)][2] / n if n else None}
                for p in CLASSES} for g in CLASSES}


def error_type(r: dict, kinds: dict) -> tuple[str, str]:

    gold, pred = r["gold"], r["pred"]
    gc, pc = gold_class(r), pred_class(pred)
    if gc != pc:
        return "decision", f"{gc}->{pc}"
    pn, gn = names(pred), names(gold)
    if pn == gn:
        return "same_names_wrong_args", ""
    if not (gn - pn):
        return "extra_calls", kind_label(pn - gn, kinds)
    if not (pn - gn):
        return "early_stop", kind_label(gn - pn, kinds)
    return "mixed_missing_extra", ""


def decomposition(rows: dict, ids, kinds: dict) -> dict:
    ids = list(ids)
    n = len(ids)
    types = {t: {"n": 0, "pts": 0.0, "cut_n": 0, "cut_pts": 0.0} for t in TYPE_ORDER}
    subs = defaultdict(lambda: {"n": 0, "pts": 0.0})
    reasons = Counter()
    cut_pts = 0.0
    for i in ids:
        r = rows[i]
        if perfect(r):
            continue
        t, s = error_type(r, kinds)
        loss = 100 * (1 - r["score"]) / n
        types[t]["n"] += 1
        types[t]["pts"] += loss
        if s:
            subs[(t, s)]["n"] += 1
            subs[(t, s)]["pts"] += loss
        why = cut_loss(r)
        if why:
            types[t]["cut_n"] += 1
            types[t]["cut_pts"] += loss
            reasons[why] += 1
            cut_pts += loss
    total = sum(v["pts"] for v in types.values())
    n_cut = sum(v["cut_n"] for v in types.values())
    dec = types["decision"]
    return {"n": n, "total_lost_pts": total, "types": types,
            "subbins": {f"{t}:{s}": v for (t, s), v in sorted(subs.items())},
            "cut": {"n": n_cut, "pts": cut_pts, "reasons": dict(reasons)},
            "decision_clean": {"n": dec["n"] - dec["cut_n"], "pts": dec["pts"] - dec["cut_pts"]},
            "perfect": sum(perfect(rows[i]) for i in ids),
            "zero": sum(rows[i]["score"] <= EPS for i in ids)}


def over_repeat(rows: dict, ids, kinds: dict) -> dict:
    out = {}
    for c in CLASSES:
        grp = [rows[i] for i in ids if gold_class(rows[i]) == c]
        o = Counter()
        for r in grp:
            pn, gn = names(r["pred"]), names(r["gold"])
            over, under = pn - gn, gn - pn
            o["over_samples"] += bool(over)
            o["over_calls"] += sum(over.values())
            for nm, k in over.items():
                o["over_" + kinds.get(nm, "unknown") + "_calls"] += k
            o["under_samples"] += bool(under)
            o["under_calls"] += sum(under.values())
            seen, rep = Counter(), 0
            for cl in r["pred"]:
                k = call_key(cl)
                rep += seen[k] > 0
                seen[k] += 1
            o["repeat_samples"] += rep > 0
            o["repeat_calls"] += rep
            bseen, brep, bl = set(), 0, r.get("blocked_calls") or []
            for cl in bl:
                k = call_key(cl)
                brep += k in bseen
                bseen.add(k)
            o["blocked_calls"] += len(bl)
            o["blocked_repeat_calls"] += brep
            o["pred_calls"] += len(r["pred"])
        n = len(grp)
        out[c] = {"n": n, **{k: o[k] for k in ("over_samples", "over_calls", "over_read_calls", "over_write_calls",
                                                "over_meta_calls", "over_unknown_calls", "under_samples", "under_calls",
                                                "repeat_samples", "repeat_calls", "blocked_calls",
                                                "blocked_repeat_calls", "pred_calls")},
                  "over_sample_rate": pct(o["over_samples"], n), "over_calls_per_sample": o["over_calls"] / n if n else None,
                  "repeat_sample_rate": pct(o["repeat_samples"], n),
                  "blocked_repeat_rate": pct(o["blocked_repeat_calls"], o["blocked_calls"])}
    return out


def cut_summary(rows: dict, ids) -> dict:
    reasons, loss = Counter(), Counter()
    for i in ids:
        why = cut_reason(rows[i])
        if why:
            reasons[why] += 1
        why2 = cut_loss(rows[i])
        if why2:
            loss[why2] += 1
    return {"flagged": sum(reasons.values()), "reasons": dict(reasons), "loss_attributed": sum(loss.values()),
            "loss_reasons": dict(loss)}


def arm_report(rows: dict, ids, kinds: dict) -> dict:
    ids = list(ids)
    rec = recalls(rows, ids)
    return {"n": len(ids), "score": mean_pct(rows[i]["score"] for i in ids),
            "recall": rec, "decision_bal": balanced(rec), "decision_clean": decision_bal(rows, ids, True),
            "write_on_ask": write_on_ask(rows, ids, kinds), "class_slack": class_slack(rows, ids),
            "confusion": confusion(rows, ids), "decomposition": decomposition(rows, ids, kinds),
            "over_repeat": over_repeat(rows, ids, kinds), "cut": cut_summary(rows, ids)}


def paired_power(base: dict, arm: dict, ids) -> dict:
    ids = list(ids)
    d = [100 * (arm[i]["score"] - base[i]["score"]) for i in ids]
    n = len(d)
    s = sd(d)
    return {"n": n, "delta": sum(d) / n if n else None, "sd_pts": s, "mde80": mde80(s, n),
            "n_changed": sum(abs(x) > 1e-7 for x in d), "better": sum(x > 1e-7 for x in d),
            "worse": sum(x < -1e-7 for x in d),
            "n_changed_calls": sum([call_key(c) for c in base[i]["pred"]] != [call_key(c) for c in arm[i]["pred"]]
                                   for i in ids)}


def slice_stats(base: dict, arm: dict, ids, slices: dict, boot=None) -> dict:

    out = {}
    ids = set(ids)
    for name, sl in slices.items():
        sel = sorted(ids & set(sl))
        if not sel:
            continue
        d = [arm[i]["score"] - base[i]["score"] for i in sel]
        e = {"n": len(sel), "n_ask": sum(gold_class(base[i]) == "ask" for i in sel),
             "base": mean_pct(base[i]["score"] for i in sel), "arm": mean_pct(arm[i]["score"] for i in sel),
             "delta": 100 * sum(d) / len(d), "se": 100 * sd(d) / math.sqrt(len(d)) if len(d) > 1 else float("nan"),
             "ask_right_base": sum(pred_class(base[i]["pred"]) == "ask" for i in sel if gold_class(base[i]) == "ask"),
             "ask_right_arm": sum(pred_class(arm[i]["pred"]) == "ask" for i in sel if gold_class(arm[i]) == "ask")}
        if boot:
            lo, hi, p = boot(d)
            e["ci95"], e["p_gt0"] = [lo, hi], p
        out[name] = e
    return out


def h1_gate(pair: dict) -> dict:

    dec = pair["decision"]
    ra, rb = pair["arm"]["recall"], pair["base"]["recall"]
    ci_hi = (dec.get("ci95") or [None, None])[1]
    drop_dec = ci_hi is not None and ci_hi < 0
    drop_ask = ra["ask"] is not None and rb["ask"] is not None and ra["ask"] < rb["ask"] - 1e-9
    drop_empty = ra["empty"] is not None and rb["empty"] is not None and ra["empty"] < rb["empty"] - 1e-9
    return {"decision_not_significantly_down": not drop_dec, "ask_gar_not_down": not drop_ask,
            "empty_gar_not_down": not drop_empty, "pass": not (drop_dec or drop_ask or drop_empty)}


def pair_report(base: dict, arm: dict, ids, kinds: dict, slices: dict | None = None, score_boot=None,
                n_boot: int = 2000, seed: int = 0) -> dict:
    ids = sorted(ids)
    out = {"n": len(ids), "base": arm_report(base, ids, kinds), "arm": arm_report(arm, ids, kinds),
           "power": paired_power(base, arm, ids), "decision": paired_decision(base, arm, ids, n_boot, seed)}
    if score_boot:
        lo, hi, p = score_boot([arm[i]["score"] - base[i]["score"] for i in ids])
        out["power"]["ci95"], out["power"]["p_gt0"] = [lo, hi], p
    out["slices"] = slice_stats(base, arm, ids, slices or {}, score_boot)
    out["h1_gate"] = h1_gate(out)
    return out
