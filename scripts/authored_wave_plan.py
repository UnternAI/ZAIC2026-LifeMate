from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import shutil
import sys
from datetime import date
from datetime import timedelta
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

RECORD = "authored_wave_plan.v1"
TEMPORAL = ("date", "date-time", "time")
ASKABLE = ("date", "date-time")
ROLES = ("M", "P1", "P2", "H")

SATURDAYS = (date(2026, 9, 5), date(2027, 2, 27))
FRIDAYS = (date(2026, 2, 1), date(2027, 4, 30))
SLOT_FOLDERS = ("flows", "scenarios")

CALC_ROLES = {"C2": ("M", "H"), "S4": ("M",), "C4T": ("M", "H"), "X4b2": ("H",), "C3": ("M", "P1", "P2", "H"), "X3": ("M",)}


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _dump(path: Path, doc, indent: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


def _hash(seed: int, *parts: str) -> int:
    return int(hashlib.sha256("/".join([str(seed), *parts]).encode()).hexdigest()[:16], 16)


def versions(family_dir: Path) -> list[int]:
    return sorted(int(v.name[1:]) for v in family_dir.iterdir() if v.is_dir() and v.name[1:].isdigit())


def saturdays() -> list[date]:
    first, last = SATURDAYS
    d = first + timedelta(days=(5 - first.weekday()) % 7)
    out = []
    while d <= last:
        out.append(d)
        d += timedelta(days=7)
    return out


def month_end_fridays(days: int = 3) -> list[date]:

    first, last = FRIDAYS
    out, d = [], first
    while d <= last:
        if d.weekday() == 4 and d.day > calendar.monthrange(d.year, d.month)[1] - days:
            out.append(d)
        d += timedelta(days=1)
    return out


def suggest_times(family: str, seed: int, taken: set[str]) -> dict[str, str]:


    def pick(pool: list[date], world: str, hours: tuple[int, int]) -> str:
        pool = [d for d in pool if d.isoformat() not in taken] or pool
        h = _hash(seed, family, world)
        day = pool[h % len(pool)]
        hour = hours[0] + (h // 97) % (hours[1] - hours[0] + 1)
        minute = 5 * ((h // 7919) % 12)
        return f"{day.isoformat()}T{hour:02d}:{minute:02d}:00+07:00"

    return {"w2": pick(saturdays(), "w2", (18, 21)), "w3": pick(month_end_fridays(), "w3", (15, 17))}


def _writes(app: dict) -> list[dict]:
    return [t for t in app["tools"] if t["kind"] == "write"]


def chain_pairs(app: dict) -> list[dict]:

    out = []
    for first in _writes(app):
        e = first["effect"]
        made = e.get("booking_collection") if e["kind"] == "book" else e["collection"] if e["kind"] == "create" else None
        if not made:
            continue
        for second in _writes(app):
            params = [p["name"] for p in second["params"] if p.get("x_ref_collection") == made]
            if second["name"] != first["name"] and params:
                out.append({"first": first["name"], "second": second["name"], "id_param": params[0], "second_effect": second["effect"]["kind"]})
    return out


def temporal_params(app: dict) -> list[dict]:
    return [
        {"tool": t["name"], "param": p["name"], "format": p["format"], "required": bool(p.get("required"))}
        for t in _writes(app)
        for p in t["params"]
        if p.get("format") in TEMPORAL
    ]


def askable_params(app: dict) -> list[dict]:

    out = []
    for t in _writes(app):
        required = [p for p in t["params"] if p.get("required")]
        for i, p in enumerate(required):
            if p.get("format") in ASKABLE:
                out.append({"tool": t["name"], "param": p["name"], "format": p["format"], "required_before": [q["name"] for q in required[:i]]})
    return out


def fuzzy_params(app: dict) -> list[dict]:
    return [
        {"tool": t["name"], "param": p["name"], "description": p.get("description", "")}
        for t in _writes(app)
        for p in t["params"]
        if p.get("fuzzy")
    ]


def candidates(apps: dict[str, dict]) -> dict:

    return {
        "chain": chain_pairs(apps["M"]),
        "missing_value": [
            {"tool": t["name"], "param": p["name"], "format": p.get("format"),
             "type": p["type"], "required_before": [q["name"] for q in t["params"][:i] if q.get("required")]}
            for t in _writes(apps["M"]) for i, p in enumerate(t["params"])
            if p.get("required") and not p.get("x_ref_collection")
            and p.get("format") not in TEMPORAL and not p.get("enum")
            and p["type"] in ("string", "integer", "number")
        ],
        "calc": {role: temporal_params(apps[role]) for role in ROLES},
        "ask_datetime": askable_params(apps["M"]),
        "composed_text": fuzzy_params(apps["H"]),
    }


def slot_entry(plan, cand: dict, *, wave: str | None = None) -> dict:

    from modules.datagen.sources.authored.flows import FLOWS
    from modules.datagen.sources.authored.tables import WAVE_RULES

    flow = FLOWS[plan.flow]
    mine: dict = {}
    missing = []
    if "chain" in plan.rules:
        mine["chain"] = cand["chain"]
        if not cand["chain"]:
            missing.append("no write tool of the main app takes the id of a row another of its writes creates")
    if "calc" in plan.rules:
        roles = CALC_ROLES.get(plan.flow, ROLES)
        mine["calc"] = {r: cand["calc"][r] for r in roles if cand["calc"][r]}
        if not mine["calc"]:
            missing.append(f"no write of the roles {', '.join(roles)} has a date, date-time or time parameter")
    if "ask_datetime" in plan.rules:
        mine["ask_datetime"] = cand["ask_datetime"]
        if not cand["ask_datetime"]:
            missing.append("no write of the main app has a required date or date-time parameter")
    history_pair = wave == "W3C" and (
        plan.flow == "A3" or (plan.flow == "X3" and "derived" in plan.rules)
    )
    if plan.flow in ("A7", "D7") or history_pair:
        mine["missing_value"] = cand["missing_value"]
        if not mine["missing_value"]:
            missing.append("no required non-id, non-enum, non-temporal value parameter in the main app")
    if plan.flow == "D6":
        mine["ask_datetime"] = cand["ask_datetime"]
        if not mine["ask_datetime"]:
            missing.append("no required date or date-time parameter for the paired ask")
    if "composed_text" in plan.rules:
        mine["composed_text"] = cand["composed_text"]
        if not cand["composed_text"]:
            missing.append("no write of the hub has a fuzzy (free-text) parameter")
    return {
        "flow": plan.flow,
        "calls": flow.shape,
        "behaviour": flow.behaviour,
        "twin": flow.twin,
        "reads": plan.reads,
        "writes": plan.writes,
        "history": plan.history,
        "phenomena": list(plan.phenomena),
        "style": plan.style,
        "rules": {r: WAVE_RULES[r] for r in plan.rules},
        "candidates": mine,
        "skip": bool(missing),
        "skip_reason": "; ".join(missing) or None,
    }


def bind_pairs(wave: str, slots: dict) -> None:

    from modules.datagen.sources.authored.tables import WAVE_DERIVED_PAIRS

    for derived, ask in WAVE_DERIVED_PAIRS.get(wave, {}).items():
        slots[derived]["paired_ask"] = ask
        slots[ask]["derived_counterpart"] = derived
        for source, target in ((ask, derived), (derived, ask)):
            if slots[source]["skip"] and not slots[target]["skip"]:
                slots[target].update(skip=True, skip_reason=f"paired slot {source} skipped: {slots[source]['skip_reason']}")


def set_wave(pack: Path, wave: str, skip: list[str]) -> None:

    from modules.datagen.sources.authored.pack import FamilyDoc
    from modules.datagen.sources.authored.pack import dump

    raw = _load(pack / "family.json")
    raw["wave"] = wave
    raw.pop("wave_skip", None)
    if skip:
        raw["wave_skip"] = sorted(skip)
    (pack / "family.json").write_text(dump(FamilyDoc.model_validate(raw)), encoding="utf-8")
    if (pack / "manifest.json").is_file():
        (pack / "manifest.json").unlink()


def plan_family(root: Path, family: str, wave: str, seed: int, copy: bool) -> dict:
    from modules.datagen.sources.authored.tables import WAVE_TABLES

    found = versions(root / "packs" / family)
    if not found:
        raise SystemExit(f"{family}: no pack version under {root / 'packs' / family}")
    newest = found[-1]
    declared = _load(root / "packs" / family / f"v{newest}" / "family.json").get("wave")
    if declared and declared != wave:
        raise SystemExit(f"{family}: v{newest} already declares {declared}; preserve it and use a separate set root for {wave}")

    n = newest - 1 if declared else newest
    base, pack = root / "packs" / family / f"v{n}", root / "packs" / family / f"v{n + 1}"
    if not base.is_dir():
        raise SystemExit(f"{family}: v{newest} declares a wave but its base v{n} is missing")
    if _load(base / "family.json").get("wave"):
        raise SystemExit(f"{family}: the base v{n} already has a wave; a family takes one wave")
    if not (base / "manifest.json").is_file():
        raise SystemExit(f"{family}: v{n} is not sealed (run the offline check of the base version first)")
    apps = {role: _load(base / "apps" / f"{role}.json") for role in ROLES}
    cand = candidates(apps)
    slots = {p.key: slot_entry(p, cand, wave=wave) for p in WAVE_TABLES[wave]}
    bind_pairs(wave, slots)
    skip = sorted(k for k, s in slots.items() if s["skip"])
    if copy:
        if not pack.exists():
            shutil.copytree(base, pack, ignore=shutil.ignore_patterns("manifest.json", "asr"))
        kept = [k for k in _load(pack / "family.json").get("wave_skip") or () if k not in skip]
        for k in kept:
            slots[k] |= {"skip": True, "skip_reason": slots[k]["skip_reason"] or "recorded with `skip`"}
        bind_pairs(wave, slots)
        set_wave(pack, wave, sorted(k for k, s in slots.items() if s["skip"]))
    taken = {str(_load(base / "worlds" / f"w{w}.json")["current_time"])[:10] for w in (0, 1)}
    times = suggest_times(family, seed, taken)
    plan = {
        "record_type": RECORD,
        "family": family,
        "wave": wave,
        "base_version": n,
        "new_version": n + 1,
        "base": str(base),
        "pack": str(pack),
        "seed": seed,
        "worlds": {
            "w2": {"current_time": times["w2"], "rule": "a Saturday between 18:00 and 21:59, not the date of w0 or w1"},
            "w3": {"current_time": times["w3"], "rule": "a Friday between 15:00 and 17:59 in the last three days of a month, not the date of w0 or w1"},
        },
        "apps": {role: {"app_id": apps[role]["app_id"], "name_vi": apps[role]["name_vi"]} for role in ROLES},
        "slots": slots,
        "voice_targets": {
            "of": len(slots),
            "say_an_app_display_name": 3,
            "say_an_invented_non_vietnamese_name": 4,
            "open_with_a_filler_at_most": 2,
        },
        "write": [f"worlds/w{w}.json" for w in (2, 3)] + [f"{folder}/{k}.json" for folder in SLOT_FOLDERS for k in slots if not slots[k]["skip"]],
        "frozen": "every other file of the pack; links.json may get new edges at its end",
    }
    _dump(root / "wave_plan" / f"{family}.json", plan)
    return {"family": family, "base_version": n, "new_version": n + 1, "slots": len(slots) - len([k for k in slots if slots[k]["skip"]]), "skip": {k: slots[k]["skip_reason"] for k in slots if slots[k]["skip"]}}


def build(args) -> list[dict]:
    root: Path = args.root.resolve()
    families = args.family or sorted(d.name for d in (root / "packs").iterdir() if d.is_dir() and versions(d))
    return [plan_family(root, f, args.wave, args.seed, not args.no_copy) for f in families]


def skip(args) -> dict:
    root: Path = args.root.resolve()
    plan_path = root / "wave_plan" / f"{args.family}.json"
    plan = _load(plan_path)
    if args.slot not in plan["slots"]:
        raise SystemExit(f"{args.slot} is not a slot of the wave {plan['wave']}")
    pack = Path(plan["pack"])
    from modules.datagen.sources.authored.tables import WAVE_DERIVED_PAIRS

    affected = {args.slot}
    for derived, ask in WAVE_DERIVED_PAIRS.get(plan["wave"], {}).items():
        if args.slot in (derived, ask):
            affected.update((derived, ask))
    current = set(_load(pack / "family.json").get("wave_skip") or ())
    current = current - affected if args.undo else current | affected
    set_wave(pack, plan["wave"], sorted(current))
    for key in affected:
        entry = plan["slots"][key]
        entry["skip"], entry["skip_reason"] = (False, None) if args.undo else (
            True, args.reason or entry.get("skip_reason") or f"left out with paired slot {args.slot}"
        )
    plan["write"] = [f"worlds/w{w}.json" for w in (2, 3)] + [f"{folder}/{k}.json" for folder in SLOT_FOLDERS for k, s in plan["slots"].items() if not s["skip"]]
    _dump(plan_path, plan)
    return {"family": args.family, "wave_skip": sorted(current)}


def _files(root: Path) -> dict[str, Path]:
    return {p.relative_to(root).as_posix(): p for p in sorted(root.rglob("*")) if p.is_file()}


def frozen_violations(base: Path, pack: Path, slots: list[str]) -> list[str]:

    old = {k: p for k, p in _files(base).items() if k != "manifest.json" and not k.startswith("asr/")}
    new = {k: p for k, p in _files(pack).items() if k != "manifest.json"}
    allowed = {f"worlds/w{w}.json" for w in (2, 3)} | {f"{folder}/{k}.json" for folder in SLOT_FOLDERS for k in slots}
    out = []
    for rel, path in old.items():
        if rel not in new:
            out.append(f"{rel}: missing in the new version")
        elif rel == "family.json":
            a, b = _load(path), _load(new[rel])
            for key in ("wave", "wave_skip"):
                b.pop(key, None)
            if a != b:
                out.append("family.json: differs from the base beyond the wave fields")
        elif rel == "links.json":
            a, b = _load(path), _load(new[rel])
            if b[: len(a)] != a:
                out.append("links.json: an edge of the base was changed or removed (new edges go at the end)")
        elif path.read_bytes() != new[rel].read_bytes():
            out.append(f"{rel}: changed (frozen)")
    for rel in sorted(set(new) - set(old) - allowed):
        out.append(f"{rel}: a file the wave does not add")
    return out


def verify(args) -> dict:
    from modules.datagen.sources.authored import lints
    from modules.datagen.sources.authored.pack import AuthoredPack
    from modules.datagen.sources.authored.tables import table_issues

    root: Path = args.root.resolve()
    plan = _load(root / "wave_plan" / f"{args.family}.json")
    base, pack = Path(plan["base"]), Path(plan["pack"])
    violations = frozen_violations(base, pack, list(plan["slots"]))
    loaded = AuthoredPack.load(pack, strict=False)
    violations += [f"{i.path}: {i.code}: {i.message}" for i in loaded.issues if i.path != "manifest.json"]
    skipped = sorted(loaded.family.wave_skip) if loaded.family else []
    want = [f"worlds/w{w}.json" for w in (2, 3)] + [f"{folder}/{k}.json" for folder in SLOT_FOLDERS for k in plan["slots"] if k not in skipped]
    violations += [f"{rel}: not written" for rel in want if not (pack / rel).is_file()]

    table = [i for i in table_issues(loaded) if int(i.path.split("/")[-1][1]) in (2, 3) and i.code != "slot_missing"]
    violations += [f"{i.path}: {i.code}: {i.message}" for i in table]
    written = sorted(k for k in loaded.flows if int(k[1]) in (2, 3))
    return {
        "family": args.family,
        "base_version": plan["base_version"],
        "new_version": plan["new_version"],
        "ok": not violations,
        "violations": violations,
        "wave_slots_written": written,
        "wave_slots_skipped": skipped,
        "voice": lints.wave_voice_report(loaded),
        "sealed": (pack / "manifest.json").is_file(),
    }


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", required=True, type=Path)
    b.add_argument("--family", action="append", default=[], help="plan these families only (default: every family of the set)")
    b.add_argument("--wave", default="W1", help="the wave table (sources/authored/tables.py, WAVE_TABLES)")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--no-copy", action="store_true", help="write plans only: no new pack version, no family.json change")
    s = sub.add_parser("skip")
    s.add_argument("--root", required=True, type=Path)
    s.add_argument("--family", required=True)
    s.add_argument("--slot", required=True)
    s.add_argument("--reason")
    s.add_argument("--undo", action="store_true", help="the slot is written after all")
    v = sub.add_parser("verify")
    v.add_argument("--root", required=True, type=Path)
    v.add_argument("--family", required=True)
    args = ap.parse_args(argv[1:])
    if args.cmd == "build":
        from modules.datagen.sources.authored.tables import WAVE_TABLES

        if args.wave not in WAVE_TABLES:
            raise SystemExit(f"unknown wave {args.wave!r}; one of {sorted(WAVE_TABLES)}")
        for line in build(args):
            print(json.dumps(line, ensure_ascii=False))
        return 0
    out = skip(args) if args.cmd == "skip" else verify(args)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0 if args.cmd == "skip" or out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
