from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def _tools(pack: Path) -> dict[str, dict]:
    out = {}
    for path in (pack / "apps").glob("*.json"):
        app = json.loads(path.read_text(encoding="utf-8"))
        for tool in app.get("tools", ()):
            out[f"{app['app_id']}.{tool['name']}"] = tool
    return out


def slot_shape(flow: dict, tools: dict[str, dict]) -> dict:

    cell, calls = flow.get("cell") or {}, list((flow.get("blueprint") or {}).get("calls") or ())
    ask = cell.get("behaviour") == "ask"
    asked = calls.pop() if ask and calls else None
    apps: list[str] = []
    for c in calls:
        a = c["tool"].split(".")[0]
        if a not in apps:
            apps.append(a)
    kinds = [(tools.get(c["tool"]) or {}).get("kind", "read") for c in calls]
    sig = " ".join(("w" if k == "write" else "r") + "ABCDEFG"[apps.index(c["tool"].split(".")[0])] for c, k in zip(calls, kinds)) or "-"
    writes = [c for c, k in zip(calls, kinds) if k == "write"]
    first = next((i for i, k in enumerate(kinds) if k == "write"), len(kinds))
    shape = {"sig": sig, "calls": len(calls), "apps": len(apps), "writes": len(writes), "reads_first": first, "write_args": [], "free_text": [], "datetime": [], "optional": 0}
    if ask:
        spec = tools.get(asked["tool"]) or {} if asked else {}
        missing = [p for p in spec.get("params", ()) if p.get("required") and p["name"] not in (asked or {}).get("args", {})]
        withheld = (flow.get("blueprint") or {}).get("ask") or {}
        name = str((withheld.get("params") or [None])[0] or (missing[0]["name"] if missing else ""))
        p = next((q for q in spec.get("params", ()) if q["name"] == name), {})
        kind = "datetime" if p.get("format") in ("date-time", "date", "time") else "number" if p.get("type") in ("integer", "number") else "id" if p.get("x_ref_collection") else "string" if p else "not stated in the flow"
        shape.update(beh="ask", ask_before=len(calls), ask_app_called=bool(asked) and asked["tool"].split(".")[0] in apps, ask_kind=kind,
                     bucket=f"ask after {min(len(calls), 3)}{'+' if len(calls) >= 3 else ''} calls")
    else:
        beh = "act" if writes else ("read_only" if calls else "empty")
        shape["beh"] = beh
        shape["bucket"] = beh if beh != "act" else (
            f"act {min(len(writes), 3)}{'+' if len(writes) >= 3 else ''}w / {min(len(apps), 3)}{'+' if len(apps) >= 3 else ''} app")
    for c in writes:
        params = {p["name"]: p for p in (tools.get(c["tool"]) or {}).get("params", ())}
        args = c.get("args") or {}
        shape["write_args"].append(len(args))
        for name, ref in args.items():
            p = params.get(name) or {}
            kind = str((ref or {}).get("kind") or "other") if isinstance(ref, dict) else "other"
            shape["optional"] += not p.get("required", True)
            if p.get("format") in ("date-time", "date", "time"):
                shape["datetime"].append(kind)
            elif p.get("fuzzy"):
                shape["free_text"].append(kind)
    return shape


def root_shapes(root: Path, slots: list[str]) -> list[dict]:
    shapes = []
    for family in sorted((root / "packs").iterdir()):
        versions = sorted((p for p in family.glob("v*") if p.is_dir()), key=lambda p: int(p.name[1:]))
        if not versions:
            continue
        pack = versions[-1]
        tools = _tools(pack)
        seen = set()
        for pattern in slots:
            for path in sorted((pack / "flows").glob(pattern + ".json")):
                if path.name not in seen:
                    seen.add(path.name)
                    shapes.append(slot_shape(json.loads(path.read_text(encoding="utf-8")), tools))
    return shapes


def _pct(n: int, d: int) -> float | None:
    return round(100 * n / d, 1) if d else None


def summary(shapes: list[dict]) -> dict:
    n = len(shapes)
    acts = [s for s in shapes if s["beh"] == "act"]
    asks = [s for s in shapes if s["beh"] == "ask"]
    args = [a for s in acts for a in s["write_args"]]
    free = Counter(k for s in shapes for k in s["free_text"])
    dts = Counter(k for s in shapes for k in s["datetime"])
    return {
        "slots": n,
        "buckets": {k: _pct(v, n) for k, v in Counter(s["bucket"] for s in shapes).most_common()},
        "orders": {k: _pct(v, n) for k, v in Counter(f"{s['beh']}: {s['sig']}" for s in shapes).most_common(14)},
        "act_reads_first_0_1_2_3plus": [_pct(sum(min(s["reads_first"], 3) == k for s in acts), len(acts)) for k in range(4)],
        "ask_before_0_1_2_3plus": [_pct(sum(min(s["ask_before"], 3) == k for s in asks), len(asks)) for k in range(4)],
        "ask_app_called_pct": _pct(sum(s["ask_app_called"] for s in asks), len(asks)),
        "ask_kinds": dict(Counter(s["ask_kind"] for s in asks)),
        "write_args_2_3_4plus": [_pct(sum(a == 2 for a in args), len(args)), _pct(sum(a == 3 for a in args), len(args)), _pct(sum(a >= 4 for a in args), len(args))],
        "optional_args_per_act": round(sum(s["optional"] for s in acts) / len(acts), 2) if acts else None,
        "free_text_args": sum(free.values()),
        "free_text_by_source_pct": {k: _pct(v, sum(free.values())) for k, v in free.most_common()},
        "act_with_free_text_pct": _pct(sum(bool(s["free_text"]) for s in acts), len(acts)),
        "datetime_by_source_pct": {k: _pct(v, sum(dts.values())) for k, v in dts.most_common()},
    }


def report(columns: dict[str, dict], reference: dict[str, dict]) -> str:
    names = list(columns)
    buckets = list(dict.fromkeys([k for c in columns.values() for k in c["buckets"]] + [k for r in reference.values() for k in r]))
    lines = ["| writes x apps | " + " | ".join(names + list(reference)) + " |", "|---|" + "---|" * (len(names) + len(reference))]
    for b in buckets:
        cells = [f"{columns[n]['buckets'].get(b, 0):g}" for n in names] + [f"{r.get(b, 0):g}" for r in reference.values()]
        lines.append(f"| {b} | " + " | ".join(cells) + " |")
    for name in names:
        c = columns[name]
        lines += ["", f"### {name} ({c['slots']} slots)",
                  "call orders, %: " + "; ".join(f"{k} {v:g}" for k, v in c["orders"].items()),
                  f"act, reads before the first write 0/1/2/3+, %: {c['act_reads_first_0_1_2_3plus']}",
                  f"ask, calls before the ask 0/1/2/3+, %: {c['ask_before_0_1_2_3plus']}; asked app already called: {c['ask_app_called_pct']} %; asked kinds: {c['ask_kinds']}",
                  f"write arguments 2 / 3 / 4+, %: {c['write_args_2_3_4plus']}; optional arguments per act slot: {c['optional_args_per_act']}",
                  f"free-text arguments: {c['free_text_args']} in {c['act_with_free_text_pct']} % of act slots; value taken from, %: {c['free_text_by_source_pct']}",
                  f"date / time arguments of writes, value taken from, %: {c['datetime_by_source_pct']}"]
    return "\n".join(lines)


def selftest() -> None:
    tools = {"a.find": {"kind": "read", "params": []},
             "a.book": {"kind": "write", "params": [{"name": "id", "required": True, "x_ref_collection": "x"}, {"name": "at", "required": True, "format": "date-time"}]},
             "b.note": {"kind": "write", "params": [{"name": "text", "required": True, "fuzzy": True}, {"name": "tag", "required": False}]}}
    act = {"cell": {"behaviour": "act"}, "blueprint": {"calls": [
        {"tool": "a.find", "args": {}}, {"tool": "a.book", "args": {"id": {"kind": "result"}, "at": {"kind": "calc"}}},
        {"tool": "b.note", "args": {"text": {"kind": "result"}, "tag": {"kind": "utterance"}}}]}}
    s = slot_shape(act, tools)
    assert s["sig"] == "rA wA wB" and s["bucket"] == "act 2w / 2 app" and s["free_text"] == ["result"] and s["datetime"] == ["calc"] and s["optional"] == 1, s
    ask = {"cell": {"behaviour": "ask"}, "blueprint": {"calls": [{"tool": "b.note", "args": {"text": {"kind": "utterance"}}}, {"tool": "a.book", "args": {"id": {"kind": "result"}}}]}}
    s = slot_shape(ask, tools)
    assert s["bucket"] == "ask after 1 calls" and s["ask_app_called"] is False and s["ask_kind"] == "datetime", s
    assert summary([slot_shape(act, tools), s])["buckets"] == {"act 2w / 2 app": 50.0, "ask after 1 calls": 50.0}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--packs", nargs="*", type=Path, default=[])
    ap.add_argument("--slots", nargs="*", default=["w[23]*"], help="globs of the flow files counted (default: the wave worlds)")
    ap.add_argument("--reference", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv[1:])
    if args.selftest:
        selftest()
        print("selftest ok")
        return 0
    columns = {root.name: summary(root_shapes(root.resolve(), args.slots)) for root in args.packs}
    reference = json.loads(args.reference.read_text(encoding="utf-8")) if args.reference else {}
    print(report(columns, reference))
    if args.json:
        args.json.write_text(json.dumps(columns, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
