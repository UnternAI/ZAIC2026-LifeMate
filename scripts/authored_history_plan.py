from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path

KINDS = (("read", 0.50), ("write", 0.21), ("read_write", 0.14), ("no_call", 0.15))
EXCHANGE_TOKENS = 300
MARGIN = 500
FALLBACK_BASE_TOKENS = 6300
SLOT_FILES = ("flows", "scenarios", "asr")


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def _hash(seed: int, *parts: str) -> int:
    return int(hashlib.sha256("/".join([str(seed), *parts]).encode()).hexdigest()[:16], 16)


def base_versions(root: Path) -> dict[str, int]:

    gen1 = root / "GEN1.json"
    if gen1.is_file() and _load(gen1).get("pack_versions"):
        return {f: int(v) for f, v in _load(gen1)["pack_versions"].items()}
    out = {}
    for d in sorted((root / "packs").iterdir()):
        versions = [int(p.name[1:]) for p in d.glob("v*") if p.name[1:].isdigit()]
        if versions:
            out[d.name] = max(versions)
    return out


def user_turns(history: list[dict]) -> int:
    return sum(1 for t in history if t.get("role") == "user")


def train_depths(train_jsonl: Path, allowed: Path | None, cap: int) -> list[int]:

    keep = {x.strip() for x in allowed.read_text(encoding="utf-8").splitlines() if x.strip()} if allowed else None
    out = []
    for line in train_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if keep is not None and row.get("id") not in keep:
            continue
        history = row.get("history")
        history = json.loads(history) if isinstance(history, str) else history or []
        n = user_turns(history)
        if n:
            out.append(min(n, cap))
    return out


def largest_remainder(hist: Counter, n: int) -> list[int]:

    total = sum(hist.values())
    exact = {d: n * c / total for d, c in hist.items()}
    got = {d: int(x) for d, x in exact.items()}
    for d in sorted(exact, key=lambda d: (-(exact[d] - got[d]), d))[: n - sum(got.values())]:
        got[d] += 1
    return sorted((d for d, c in got.items() for _ in range(c)), reverse=True)


def app_tokens(train_catalog: Path) -> dict[str, int]:
    return {a["id"]: len(json.dumps(a, ensure_ascii=False)) // 3 for a in _load(train_catalog)["apps"] if a["id"] != "sys"}


def specs_of(check: Path) -> dict[str, dict]:

    out = {}
    for path in sorted((check / "work" / "apps").glob("*/appspec.json")):
        out[path.parent.name] = _load(path)
    return out


def tool_index(specs: dict[str, dict]) -> dict[str, dict]:

    out = {}
    for app, spec in specs.items():
        for t in spec.get("tools") or ():
            e = t.get("effect") or {}
            colls = [c for c in (e.get("collection"), e.get("booking_collection")) if c]
            out[f"{app}.{t['name']}"] = {"kind": t.get("kind"), "collections": [f"{app}.{c}" for c in colls], "params": {p["name"]: p for p in t.get("params") or ()}}
    return out


def row_ids(result, app: str) -> list[str]:

    out: list[str] = []

    def walk(node) -> None:
        if isinstance(node, dict):
            if "id" in node and len(node) > 1:
                out.append(f"{app}:{node['id']}")
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(result)
    return out


def slot_facts(flow: dict, scenario: dict, report: dict, tools: dict[str, dict], family_apps: list[str]) -> dict:

    bp = flow["blueprint"]
    final_tools = {c["tool"] for c in bp.get("calls") or ()}
    rows: list[str] = []
    asked, withheld, must_say, must_not_say = None, [], [], []
    for session in report.get("sessions") or ():
        ask = session.get("ask")
        if ask:
            asked = ask.get("tool")
            final_tools.add(ask["tool"])
        for call in session.get("calls") or ():
            if not str(call.get("name")).startswith("sys."):
                final_tools.add(call["name"])
                rows += row_ids(call.get("result"), call["name"].split(".")[0])
        for turn in session.get("history") or ():
            for call in turn.get("calls") or ():
                rows += row_ids(call.get("result"), call["name"].split(".")[0])
        withheld += [str(w) for w in session.get("withheld") or ()]
        must_say += [str(w) for w in session.get("must_say") or ()]
        must_not_say += [str(w) for w in session.get("must_not_say") or ()]
    final_apps = sorted({t.split(".")[0] for t in final_tools})
    existing_tools = sorted({c["tool"] for t in bp.get("history") or () for c in t.get("tool_calls") or ()})
    return {
        "flow": flow.get("flow"),
        "behaviour": flow["cell"]["behaviour"],
        "history_kind": flow["cell"]["history"],
        "style": scenario.get("style"),
        "twin": bool(flow.get("twin")),
        "existing_user_turns": user_turns(bp.get("history") or []),
        "existing_history_tools": existing_tools,
        "final_tools": sorted(final_tools),
        "final_apps": final_apps,
        "free_apps": [a for a in family_apps if a not in final_apps],
        "final_collections": sorted({c for t in final_tools for c in (tools.get(t) or {}).get("collections", ())}),
        "final_read_rows": sorted(set(rows)),
        "asked_tool": asked,
        "asked_app": asked.split(".")[0] if asked else None,
        "withheld": sorted(set(withheld)),
        "must_say": sorted(set(must_say)),
        "must_not_say": sorted(set(must_not_say)),
    }


def draw_kinds(seed: int, family: str, slot: str, k: int) -> list[str]:

    rng = random.Random(_hash(seed, family, slot, "kinds"))
    names, weights = [n for n, _ in KINDS], [w for _, w in KINDS]
    kinds = rng.choices(names, weights=weights, k=k)
    if kinds and kinds[0] == "no_call":
        later = next((i for i, x in enumerate(kinds) if x != "no_call"), None)
        if later is None:
            kinds[0] = "read"
        else:
            kinds[0], kinds[later] = kinds[later], kinds[0]
    return kinds


def build(args) -> dict:
    root: Path = args.root.resolve()
    versions = base_versions(root)
    families = [f for f in versions if not args.family or f in args.family]
    base_tokens = _load(root / "base_tokens.json") if (root / "base_tokens.json").is_file() else {}
    distractors = _load(root / "distractors.json") if (root / "distractors.json").is_file() else {}
    tokens = app_tokens(args.train_catalog)

    slots, facts = [], {}
    for family, n in versions.items():
        pack, check = root / "packs" / family / f"v{n}", root / args.base_check / family
        if not (check / "report.json").is_file() or not _load(check / "report.json").get("ok"):
            raise SystemExit(f"{family}: no clean base check at {check} (run the offline check of v{n} first)")
        specs = specs_of(check)
        tools, family_apps = tool_index(specs), sorted(specs)
        for path in sorted((pack / "flows").glob("*.json")):
            slot, flow = path.stem, _load(path)
            f = slot_facts(flow, _load(pack / "scenarios" / path.name), _load(check / "slots" / path.name), tools, family_apps)
            facts[(family, slot)] = f
            if f["history_kind"] == "none" or not f["existing_user_turns"]:
                continue
            room = args.budget - int((base_tokens.get(family) or {}).get(slot, FALLBACK_BASE_TOKENS)) - MARGIN
            room -= sum(tokens.get(a, 0) for a in (distractors.get(family) or {}).get(slot, ()))
            slots.append({"family": family, "slot": slot, "room": room, "max_add": max(0, room // EXCHANGE_TOKENS)})
    depths = largest_remainder(Counter(train_depths(args.train_jsonl, args.allowed_ids, args.cap)), len(slots))
    slots.sort(key=lambda s: (-s["max_add"], _hash(args.seed, s["family"], s["slot"])))
    for s, depth in zip(slots, depths):
        have = facts[(s["family"], s["slot"])]["existing_user_turns"]
        s["drawn"] = depth
        s["add"] = max(0, min(depth, have + s["max_add"]) - have)
    written = {}
    for family in families:
        n = versions[family]
        base, pack = root / "packs" / family / f"v{n}", root / "packs" / family / f"v{n + 1}"
        if not args.no_copy and not pack.exists():
            skip = ["manifest.json", *(["asr"] if args.no_asr else [])]
            shutil.copytree(base, pack, ignore=shutil.ignore_patterns(*skip))
        change, same = {}, []
        for s in sorted((x for x in slots if x["family"] == family), key=lambda x: x["slot"]):
            if not s["add"]:
                same.append(s["slot"])
                continue
            f = facts[(family, s["slot"])]
            change[s["slot"]] = {
                "add_exchanges": s["add"],
                "turn_kinds": draw_kinds(args.seed, family, s["slot"], s["add"]),
                "target_user_turns": f["existing_user_turns"] + s["add"],
                "drawn_user_turns": s["drawn"],
                "token_allowance": s["room"],
                **f,
            }
        plan = {
            "record_type": "authored_history_plan.v1",
            "family": family,
            "base_version": n,
            "new_version": n + 1,
            "base": str(base),
            "pack": str(pack),
            "base_check": str(root / args.base_check / family),
            "asr_files": not args.no_asr,
            "seed": args.seed,
            "change": change,
            "unchanged_history_slots": same,
            "trimmed": {},
            "reverted": [],
        }
        _dump(root / "history_plan" / f"{family}.json", plan)
        written[family] = {"change": len(change), "add": sum(c["add_exchanges"] for c in change.values())}
    return {"families": written, "shape": shape(root, versions)}


def shift_steps(history: list[dict], by: int) -> None:

    for turn in history:
        for call in turn.get("tool_calls") or ():
            for ref in call["args"].values():
                if ref.get("kind") == "result" and ref.get("step") is not None:
                    ref["step"] += by


def trim(args) -> dict:
    root: Path = args.root.resolve()
    plan_path = root / "history_plan" / f"{args.family}.json"
    plan = _load(plan_path)
    base, pack, slot = Path(plan["base"]), Path(plan["pack"]), args.slot
    entry = plan["change"].get(slot)
    if entry is None:
        raise SystemExit(f"{args.family}.{slot} is not a slot the plan changes")
    name = f"{slot}.json"
    if args.revert or args.drop >= entry["add_exchanges"]:
        for d in SLOT_FILES:
            if (base / d / name).is_file() and (pack / d).is_dir():
                shutil.copyfile(base / d / name, pack / d / name)
        plan["reverted"] = sorted({*plan["reverted"], slot})
        plan["change"].pop(slot)
        _dump(plan_path, plan)
        return {"slot": slot, "reverted": True}
    k = args.drop
    flow = _load(pack / "flows" / name)
    history = flow["blueprint"]["history"]
    added = len(history) - len(_load(base / "flows" / name)["blueprint"]["history"])
    if added != 2 * entry["add_exchanges"]:
        raise SystemExit(f"{slot}: the pack holds {added // 2} added exchanges, the plan says {entry['add_exchanges']}")
    dropped_calls = sum(len(t.get("tool_calls") or ()) for t in history[: 2 * k])
    flow["blueprint"]["history"] = history[2 * k :]
    shift_steps(flow["blueprint"]["history"], -dropped_calls)
    _dump(pack / "flows" / name, flow)
    scenario = _load(pack / "scenarios" / name)
    for request in scenario["requests"].values():
        request["history_texts"] = request["history_texts"][2 * k :]
    _dump(pack / "scenarios" / name, scenario)
    if (pack / "asr" / name).is_file():
        asr = _load(pack / "asr" / name)
        for role in asr["hyps"].values():
            role["history"] = role["history"][k:]
        _dump(pack / "asr" / name, asr)
    entry["add_exchanges"] -= k
    entry["turn_kinds"] = entry["turn_kinds"][k:]
    entry["target_user_turns"] -= k
    plan["trimmed"][slot] = plan["trimmed"].get(slot, 0) + k
    if (pack / "manifest.json").is_file():
        (pack / "manifest.json").unlink()
    _dump(plan_path, plan)
    return {"slot": slot, "dropped_exchanges": k, "left": entry["add_exchanges"]}


def shape(root: Path, versions: dict[str, int] | None = None) -> dict:

    depths, kinds = [], Counter()
    for path in sorted((root / "history_plan").glob("*.json")):
        plan = _load(path)
        for entry in plan["change"].values():
            depths.append(entry["target_user_turns"])
            kinds.update(entry["turn_kinds"])
        base = Path(plan["base"])
        for slot in [*plan["unchanged_history_slots"], *plan["reverted"]]:
            depths.append(user_turns(_load(base / "flows" / f"{slot}.json")["blueprint"]["history"]))
    if not depths:
        return {}
    q = lambda f: sorted(depths)[min(len(depths) - 1, int(f * len(depths)))]
    total = sum(kinds.values())
    return {
        "history_slots": len(depths),
        "earlier_user_turns": {"mean": round(statistics.fmean(depths), 2), "p50": q(0.5), "p90": q(0.9), "max": max(depths)},
        "histogram": dict(sorted(Counter(depths).items())),
        "added_exchanges": total,
        "added_kinds": {k: round(v / total, 3) for k, v in sorted(kinds.items())} if total else {},
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", required=True, type=Path)
    b.add_argument("--train-jsonl", required=True, type=Path)
    b.add_argument("--allowed-ids", type=Path, help="train ids that may be counted (one per line)")
    b.add_argument("--train-catalog", required=True, type=Path)
    b.add_argument("--family", action="append", default=[], help="write the plan (and the copy) of these families only")
    b.add_argument("--base-check", default="check_orch", help="folder under the set root with the base packs' checks")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--cap", type=int, default=10, help="deepest history in earlier user turns")
    b.add_argument("--budget", type=int, default=13500, help="tokens a case may reach")
    b.add_argument("--no-asr", action="store_true", help="the new version has no asr/ directory (stage scenarios)")
    b.add_argument("--no-copy", action="store_true", help="write plans only")
    t = sub.add_parser("trim")
    t.add_argument("--root", required=True, type=Path)
    t.add_argument("--family", required=True)
    t.add_argument("--slot", required=True)
    t.add_argument("--drop", type=int, default=1, help="added exchanges to drop from the front")
    t.add_argument("--revert", action="store_true", help="put the base version's files of the slot back")
    s = sub.add_parser("show")
    s.add_argument("--root", required=True, type=Path)
    s.add_argument("--train-jsonl", type=Path)
    s.add_argument("--allowed-ids", type=Path)
    s.add_argument("--cap", type=int, default=10)
    args = ap.parse_args(argv[1:])
    if args.cmd == "build":
        out = build(args)
    elif args.cmd == "trim":
        out = trim(args)
    else:
        out = {"set": shape(args.root.resolve())}
        if args.train_jsonl:
            depths = train_depths(args.train_jsonl, args.allowed_ids, args.cap)
            out["train"] = {"sessions_with_history": len(depths), "mean": round(statistics.fmean(depths), 2), "histogram": dict(sorted(Counter(depths).items()))}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
