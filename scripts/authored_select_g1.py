from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from authored_select import (ASK, DEFAULT_ARG_KINDS, DEFAULT_TYPES, derived_kind, digest, md_table, must_take, pick_round_robin,
                             read_e4)


GROUPS = ("mixed", "new_only")


def tool_tables(catalogs: list[Path]) -> tuple[dict[str, str], dict[str, str], set[str]]:

    kind: dict[str, str] = {}
    app: dict[str, str] = {}
    first_apps: set[str] = set()
    for i, path in enumerate(catalogs):
        for a in json.loads(path.read_text(encoding="utf-8")).get("apps", ()):
            if i == 0:
                first_apps.add(a["id"])
            for t in a.get("tools", ()):
                kind.setdefault(t["name"], t.get("kind", ""))
                app.setdefault(t["name"], t.get("app") or a["id"])
    return kind, app, first_apps


def audit_label(ex: dict, case: str) -> str:

    a = ex["audit"]
    v = a["verdicts"]
    if case in a["excluded"]:
        return a["excluded"][case] or "excluded"
    if v is not None and case in v:
        return ":".join(x for x in (v[case], a["category"].get(case, "")) if x and x != "none") if v[case] != "ok" else ""
    if v is not None:
        return "pending" if a["partial"] else "no_verdict"
    return ""


def attach(sets: list[dict], table: dict) -> dict:

    used: set = set()
    for ex in sets:
        for s in ex["sessions"].values():
            key = next((k for k in ((ex["name"], s["case_id"]), (ex["folder"], s["case_id"]), (None, s["case_id"])) if k in table), None)
            e = table[key] if key else None
            if key:
                used.add(key)
            s["e4"] = e
            s["status"] = "unprobed" if e is None else "pass" if e["pass"] else "fail"
            s["kind"] = (e or {}).get("kind") or s["derived_kind"]
            s["failure_type"] = ((e or {}).get("failure_type") or "(type missing)") if s["status"] == "fail" else None
            s["arg_kinds"] = sorted({str(a.get("kind")) for a in (e or {}).get("failure_args") or () if isinstance(a, dict)})
    return {"lines_without_session": dict(Counter(str(k[0]) for k in table if k not in used))}


def audit_state(ex: dict, allowed: set[str]) -> str:

    if ex["audit"]["verdicts"] is not None:
        return "partial" if ex["audit"]["partial"] else "audited"
    return "unaudited-allowed" if ex["name"] in allowed else "skipped"


def is_eligible(ex: dict, s: dict) -> bool:

    if s["case_id"] in ex["audit"]["excluded"]:
        return False
    if ex["status"] in ("audited", "partial"):
        return ex["audit"]["verdicts"].get(s["case_id"]) == "ok"
    return ex["status"] == "unaudited-allowed"


def tier_of(s: dict, types: list[str], arg_kinds: list[str]) -> int:

    if s["status"] == "fail" and must_take(s, types, arg_kinds, False)[0]:
        return 1
    if s["writes"] >= 2 and s["status"] in ("pass", "unprobed"):
        return 2
    if s["apps"] <= 1 and s["writes"] <= 1 and s["status"] == "pass":
        return 4
    return 3


def removal_key(s: dict) -> tuple:

    return s["tier"], digest(s["case_id"]), s["set"]


def cap_ask(sel: list[dict], share: float, counter: int, counter_asks: int) -> list[dict]:
    keep, gone = list(sel), []
    while keep:
        asks = [s for s in keep if s["ask"]]
        if not asks or len(asks) + counter_asks <= share * (len(keep) + counter) + 1e-9:
            break
        victim = max(asks, key=removal_key)
        keep = [s for s in keep if s is not victim]
        gone.append(victim)
    return gone


def cap_family(sel: list[dict], share: float, counter: int) -> tuple[list[dict], float]:
    keep, gone = list(sel), []
    fams = Counter(s["family"] for s in keep)
    cap = max(share, 1 / len(fams)) if fams else share
    while keep:
        count = Counter(s["family"] for s in keep)
        fam = max(count, key=lambda f: (count[f], digest(f), f))
        if count[fam] <= cap * (len(keep) + counter) + 1e-9:
            break
        victim = max((s for s in keep if s["family"] == fam), key=removal_key)
        keep = [s for s in keep if s is not victim]
        gone.append(victim)
    return gone, cap


def run_g1(sets: list[dict], opt: dict) -> dict:
    allowed = set(opt["allow_unaudited"])
    for ex in sets:
        ex["status"] = audit_state(ex, allowed)
    sessions = [s for ex in sets for s in ex["sessions"].values()]
    dev_f = set(opt["dev_families"])
    families = {s["family"] for s in sessions}
    for ex in sets:
        for s in ex["sessions"].values():
            s["dev"] = s["family"] in dev_f
            s["eligible"] = is_eligible(ex, s)
            s["tier"], s["split"] = None, "out"
            if s["dev"]:
                s["split"] = "dev"
    train_pool = [s for s in sessions if s["eligible"] and not s["dev"]]
    mixed = [s for s in train_pool if s["group"] == "mixed"]
    for s in mixed:
        s["tier"] = 0
    pool = [s for s in train_pool if s["group"] == "new_only"]
    for s in pool:
        s["tier"] = tier_of(s, opt["types"], opt["arg_kinds"])
    taken: list[dict] = []
    for tier in (1, 2, 3, 4):
        taken += pick_round_robin([s for s in pool if s["tier"] == tier], opt["new_only_quota"] - len(taken))
    sel = mixed + taken
    before_caps = list(sel)
    ask_gone: list[dict] = []
    fam_gone: list[dict] = []
    cap_used = opt["max_family_share"]
    rounds = 0
    while True:
        rounds += 1
        a = cap_ask(sel, opt["max_ask_share"], opt["counter"], opt["counter_asks"])
        sel = [s for s in sel if not any(s is x for x in a)]
        f, cap_used = cap_family(sel, opt["max_family_share"], opt["counter"])
        sel = [s for s in sel if not any(s is x for x in f)]
        ask_gone, fam_gone = ask_gone + a, fam_gone + f
        if not (a or f):
            break
    for s in sel:
        s["split"] = "train"
    return {"selected": sel, "before_caps": before_caps, "ask_removed": ask_gone, "family_removed": fam_gone, "cap_used": cap_used, "rounds": rounds,
            "taken_new_only": taken, "pool": pool, "mixed": mixed, "dev_families": sorted(dev_f), "families": families,
            "unknown_dev_families": sorted(dev_f - families), "sessions": sessions}


def parse_kv(items: list[str], what: str, group: bool = False) -> dict:
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"{what} needs NAME=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
