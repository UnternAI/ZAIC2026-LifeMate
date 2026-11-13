from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

OWN = 4

TOKEN_ALLOWANCE = 3500


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def train_shape(train_jsonl: Path) -> tuple[list[int], Counter]:
    counts, freq = [], Counter()
    for r in _rows(train_jsonl):
        apps = list(((r.get("context") or {}).get("installed_apps") or {}))
        counts.append(len(apps))
        freq.update(apps)
    return counts, freq


def app_tokens(train_catalog: Path) -> dict[str, int]:
    doc = json.loads(train_catalog.read_text(encoding="utf-8"))
    return {a["id"]: len(json.dumps(a, ensure_ascii=False)) // 3 for a in doc["apps"] if a["id"] != "sys"}


def _rng(seed: int, family: str, slot: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{seed}/{family}/{slot}".encode()).hexdigest()[:16], 16))


def build(root: Path, train_jsonl: Path, train_catalog: Path, seed: int, excluded: frozenset[str] = frozenset()) -> dict:

    counts, freq = train_shape(train_jsonl)
    tokens = {a: n for a, n in app_tokens(train_catalog).items() if a not in excluded}
    drops_path = root / "distractor_drops.json"
    drops = json.loads(drops_path.read_text(encoding="utf-8")) if drops_path.is_file() else {}
    out: dict[str, dict[str, list[str]]] = {}
    for path in sorted((root / "distractor_plan").glob("*.json")):
        family, plan = path.stem, json.loads(path.read_text(encoding="utf-8"))
        per_slot = {s["slot"]: set(s["unsafe"]) for s in plan["slots"]}
        every = set().union(*per_slot.values()) if per_slot else set()
        out[family] = {}
        for slot in SLOTS:

            unsafe = set(plan["family_unsafe"]) | per_slot.get(slot, every) | set(drops.get(family, {}).get(slot, ()))
            pool = sorted(a for a in tokens if a not in unsafe)
            rng = _rng(seed, family, slot)
            want = max(0, rng.choice(counts) - OWN)
            picked, spent = [], 0
            while pool and len(picked) < want:
                app = rng.choices(pool, weights=[freq[a] + 1 for a in pool])[0]
                pool.remove(app)
                if spent + tokens[app] <= TOKEN_ALLOWANCE:
                    picked.append(app)
                    spent += tokens[app]
            out[family][slot] = picked
    (root / "distractors.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return out


def _drop(path: Path, doc: dict, family: str, slot: str, apps: list[str]) -> None:

    doc[family][slot] = [a for a in doc[family][slot] if a not in apps]
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    drops_path = path.parent / "distractor_drops.json"
    drops = json.loads(drops_path.read_text(encoding="utf-8")) if drops_path.is_file() else {}
    kept = drops.setdefault(family, {}).setdefault(slot, [])
    kept += [a for a in apps if a not in kept]
    drops_path.write_text(json.dumps(drops, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def used(path: Path, family: str, runs: list[Path]) -> dict[str, list[str]]:

    import sqlite3

    doc = json.loads(path.read_text(encoding="utf-8"))
    entry = doc.get(family) or {}
    newest: dict[str, tuple[str, Path, str]] = {}
    for run in runs:
        ledger = run / "ledger.sqlite"
        if not ledger.is_file():
            continue
        con = sqlite3.connect(f"file:{ledger}?mode=ro", uri=True)
        try:
            created = (con.execute("SELECT value FROM meta WHERE key='created'").fetchone() or [""])[0]
            for plan_id, ref in con.execute("SELECT plan_id, source_ref FROM slots"):
                slot = ".".join(str(ref).split(".")[-2:])
                if slot not in newest or (created, run.name) > newest[slot][:1] + (newest[slot][1].name,):
                    newest[slot] = (created, run, plan_id)
        finally:
            con.close()
    found: dict[str, list[str]] = {}
    for slot, (_, run, plan_id) in sorted(newest.items()):
        installed = set(entry.get(slot) or ())
        if not installed:
            continue
        con = sqlite3.connect(f"file:{run / 'ledger.sqlite'}?mode=ro", uri=True)
        try:
            shas = [r[0] for r in con.execute("SELECT rollout_sha FROM attempts WHERE plan_id=?", (plan_id,))]
        finally:
            con.close()
        called: set[str] = set()
        for sha in shas:
            blob = next(iter((run / "blobs").rglob(sha + "*")), None)
            if blob is None:
                continue
            rollout = json.loads(blob.read_text(encoding="utf-8"))
            names = [c.get("name") for c in rollout.get("env_calls") or ()]
            names += [(t.get("call") or {}).get("name") for t in rollout.get("turns") or ()]
            called |= {str(n).split(".")[0] for n in names if n}
        hit = sorted(called & installed)
        if hit:
            found[slot] = hit
            _drop(path, doc, family, slot, hit)
    return found


def profile(doc: dict, train_jsonl: Path) -> dict:
    counts, _ = train_shape(train_jsonl)
    ours = [OWN + len(apps) for slots in doc.values() for apps in slots.values()]
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
    shape = lambda xs: {"mean": round(statistics.fmean(xs), 1), "p10": q(xs, 0.1), "p50": q(xs, 0.5), "p90": q(xs, 0.9), "max": max(xs)}
    used = Counter(a for slots in doc.values() for apps in slots.values() for a in apps)
    return {"train": shape(counts), "set": shape(ours), "slots": len(ours), "distinct_distractors": len(used), "top": used.most_common(8)}


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--root", required=True, type=Path)
    b.add_argument("--train-jsonl", required=True, type=Path)
    b.add_argument("--train-catalog", required=True, type=Path)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--exclude-apps", type=Path, default=Path("configs/lao_apps.txt"),
                   help="file of train app ids that must not be installed (default: the leave-apps-out apps)")
    d = sub.add_parser("drop")
    d.add_argument("--root", required=True, type=Path)
    d.add_argument("--family", required=True)
    d.add_argument("--slot", required=True)
    d.add_argument("--app", required=True)
    u = sub.add_parser("used")
    u.add_argument("--file", required=True, type=Path)
    u.add_argument("--family", required=True)
    u.add_argument("--runs", nargs="+", required=True, type=Path)
    p = sub.add_parser("profile")
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--train-jsonl", required=True, type=Path)
    args = ap.parse_args(argv[1:])
    if args.cmd == "build":
        if not args.exclude_apps.is_file():
            print(f"{args.exclude_apps}: the list of excluded apps is required (leave-apps-out apps)", file=sys.stderr)
            return 2
        excluded = frozenset(args.exclude_apps.read_text(encoding="utf-8").split())
        doc = build(args.root, args.train_jsonl, args.train_catalog, args.seed, excluded)
        report = profile(doc, args.train_jsonl)
        report["excluded_apps"] = len(excluded)
        report["slots_with_an_excluded_app"] = sum(1 for slots in doc.values() for apps in slots.values() if excluded & set(apps))
        print(json.dumps(report, ensure_ascii=False))
        return 0
    if args.cmd == "used":
        print(json.dumps({"dropped": used(args.file, args.family, args.runs)}, ensure_ascii=False))
        return 0
    path = args.root / "distractors.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    if args.cmd == "drop":
        apps = doc.get(args.family, {}).get(args.slot, [])
        if args.app not in apps:
            print(f"{args.family}.{args.slot} does not install {args.app}", file=sys.stderr)
            return 1
        _drop(path, doc, args.family, args.slot, [args.app])
        print(f"dropped {args.app} from {args.family}.{args.slot}")
        return 0
    print(json.dumps(profile(doc, args.train_jsonl), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
