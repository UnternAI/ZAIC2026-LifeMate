from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ASK = "sys.ask_missing_info"
ARG_TYPE = "wrong argument"
FREE_TEXT_TYPE = "wrong free text"
FREE_TEXT_KINDS = {"free text", "text"}
DROP_TIME = ("any_resolved", "odd_minute")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def derived_kind(calls: list[dict], tool_kind: dict[str, str]) -> str:

    non_sys = [c for c in calls if not str(c.get("name", "")).startswith("sys.")]
    writes = sum(tool_kind.get(c.get("name")) == "write" for c in calls)
    apps = len({str(c.get("name", "")).split(".")[0] for c in non_sys})
    if any(c.get("name") == ASK for c in calls):
        return "ask"
    if not calls:
        return "empty"
    if not writes:
        return "read-only"
    return "multi-app" if apps >= 2 else "one app, one write" if writes == 1 else "one-app chain, 2+ writes"


def failure_label(s: dict) -> str:
    return s["failure_type"] if s["status"] == "fail" else s["status"]


def snapshot(sessions: list[dict]) -> dict:
    return {"sessions": len(sessions), "by_kind": dict(sorted(Counter(s["kind"] for s in sessions).items())),
            "by_family": dict(sorted(Counter(s["family"] for s in sessions).items())),
            "by_failure_type": dict(sorted(Counter(failure_label(s) for s in sessions).items())), "ask": sum(s["behaviour"] == "ask" for s in sessions),
            "reference": sum(bool(s.get("reference")) for s in sessions)}


def order_key(s: dict) -> tuple:
    return digest(s["case_id"]), s["case_id"], s["set"]


def dev_split(families: set[str], share: float, explicit: set[str] | None) -> set[str]:

    if explicit is not None:
        return set(explicit) & families
    return set(sorted(families, key=lambda f: (digest(f), f))[: round(share * len(families))])


def must_take(s: dict, types: list[str], arg_kinds: list[str], keep_free_text: bool) -> tuple[bool, str | None]:

    ft, kinds = s["failure_type"], set(s["arg_kinds"])
    free_only = ft == FREE_TEXT_TYPE or (ft == ARG_TYPE and bool(kinds) and kinds <= FREE_TEXT_KINDS)
    if free_only and keep_free_text:
        return True, None
    if ft not in types:
        return False, LEFT_REASONS[0] if free_only else LEFT_REASONS[2]
    if ft == ARG_TYPE and not kinds & set(arg_kinds):
        return False, LEFT_REASONS[0] if free_only else LEFT_REASONS[1]
    return True, None


def pick_round_robin(pool: list[dict], n: int) -> list[dict]:

    seen: Counter = Counter()
    ranked = []
    for s in sorted(pool, key=order_key):
        ranked.append((seen[s["family"]], order_key(s), s))
        seen[s["family"]] += 1
    return [s for _, _, s in sorted(ranked, key=lambda x: x[:2])][:n]


def cap_group(sel: list[dict], member, share: float) -> list[dict]:

    keep, gone = list(sel), []
    while keep:
        group = [s for s in keep if member(s)]
        if len(group) <= share * len(keep) + 1e-9:
            break
        victim = max([s for s in group if s["origin"] == "pass"] or group, key=order_key)
        keep = [s for s in keep if s is not victim]
        gone.append(victim)
    return gone


def cap_ask(sel: list[dict], share: float) -> list[dict]:

    return cap_group(sel, lambda s: s["behaviour"] == "ask", share)


def cap_reference(sel: list[dict], share: float) -> list[dict]:

    return cap_group(sel, lambda s: bool(s.get("reference")), share)


def droppable(r: dict, usable: bool) -> bool:

    return usable and r["step_kind"] == "call" and r["thinking_source"] == "none" and r["time_source"] in DROP_TIME


def only_write_dropped(s: dict, usable: bool) -> bool | None:

    calls = [r for r in s["rows"] if r["step_kind"] == "call"]
    if not any(droppable(r, usable) for r in calls):
        return False
    if any(r.get("write") is None for r in calls):
        return None
    writes = [r for r in calls if r["write"]]
    return len(writes) == 1 and droppable(writes[0], usable)


def cap_family(sel: list[dict], share: float) -> tuple[list[dict], float]:

    keep, gone = list(sel), []
    count = Counter(s["family"] for s in keep)
    cap = max(share, 1 / len(count)) if count else share
    while keep:
        count = Counter(s["family"] for s in keep)
        fam = max(count, key=lambda f: (count[f], digest(f), f))
        if count[fam] <= cap * len(keep) + 1e-9:
            break
        mine = [s for s in keep if s["family"] == fam]
        victim = max([s for s in mine if s["origin"] == "pass"] or mine, key=order_key)
        keep = [s for s in keep if s is not victim]
        gone.append(victim)
    return gone, cap


def md_table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]


def compare(before: dict, after: dict, field: str, label: str, ref: bool = False) -> list[str]:

    keys = sorted(set(before[field]) | set(after[field]))
    rows = [[k, before[field].get(k, 0), after[field].get(k, 0)] for k in keys]
    if ref:
        rows.append(["of these: label_source reference_free_text", before["reference"], after["reference"]])
    return md_table([label, "before", "after"], rows)


def totals(table: dict) -> dict:
    return {k: sum(v[k] for v in table.values()) for k in next(iter(table.values()))} if table else {}


def removed_list(r: dict) -> str:
    return (": " + ", ".join(f"{x['set']}/{x['case_id']}" for x in r["removed"][:20]) + (" ..." if len(r["removed"]) > 20 else "")) if r["removed"] else ""


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
