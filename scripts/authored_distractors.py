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

CAP = 13500
MARGIN = 300
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def recipe_lists(recipe: str | Path) -> tuple[frozenset[str], frozenset[str]]:

    from modules.datagen.runtime.configuration import load_config
    from modules.datagen.sources.curriculum.splits import build_splits
    from modules.datagen.sources.curriculum.splits import read_id_list

    cfg = load_config(Path(recipe))
    excluded = frozenset(a for rel in cfg.splits.exclude_apps for a in read_id_list(rel))
    return frozenset(build_splits(cfg).allowed_ids), excluded


def train_shape(train_jsonl: Path, allowed: frozenset[str] | None = None) -> tuple[list[int], Counter]:

    counts, freq = [], Counter()
    for r in _rows(train_jsonl):
        if allowed is not None and r["id"] not in allowed:
            continue
        apps = list(((r.get("context") or {}).get("installed_apps") or {}))
        counts.append(len(apps))
        freq.update(apps)
    return counts, freq


def app_tokens(train_catalog: Path) -> dict[str, int]:

    doc = json.loads(train_catalog.read_text(encoding="utf-8"))
    return {a["id"]: len(json.dumps(a, ensure_ascii=False)) // 3 for a in doc["apps"] if a["id"] != "sys"}


def _rng(seed: int, family: str, slot: str) -> random.Random:
    return random.Random(int(hashlib.sha256(f"{seed}/{family}/{slot}".encode()).hexdigest()[:16], 16))


def newest_pack(root: Path, family: str) -> Path | None:
    base = root / "packs" / family
    versions = sorted((p for p in base.iterdir() if p.is_dir() and p.name[1:].isdigit()), key=lambda p: int(p.name[1:])) if base.is_dir() else []
    return versions[-1] if versions else None


def slot_texts(pack: Path | None) -> dict[str, tuple[str, list[str]]]:

    out: dict[str, tuple[str, list[str]]] = {}
    if pack is None:
        return out
    for path in sorted((pack / "flows").glob("w*.json")):
        flow = json.loads(path.read_text(encoding="utf-8"))
        scenario = pack / "scenarios" / path.name
        texts: list[str] = []
        if scenario.is_file():
            for req in json.loads(scenario.read_text(encoding="utf-8"))["requests"].values():
                texts += [v["audio_text"] for v in req.get("variants") or ()] + list(req.get("history_texts") or ())
        out[path.stem] = (str((flow.get("cell") or {}).get("behaviour")), texts)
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


def recheck(root: Path, family: str, train_catalog: Path, recipe: str | Path = RECIPE) -> dict[str, list[str]]:

    from modules.datagen.sources.authored import distractors

    _, excluded = recipe_lists(recipe)
    catalog = {a["id"]: a for a in json.loads(train_catalog.read_text(encoding="utf-8"))["apps"] if a["id"] != "sys" and a["id"] not in excluded}
    generic = distractors.generic_bigrams(catalog.values())
    path = root / "distractors.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    found: dict[str, list[str]] = {}
    for slot, (_, said) in sorted(slot_texts(newest_pack(root, family)).items()):
        hit = [app for app in doc.get(family, {}).get(slot, ()) if app in catalog and distractors.serves(catalog[app], said, generic)]
        if hit:
            found[slot] = hit
            _drop(path, doc, family, slot, hit)
    return found


def profile(doc: dict, train_jsonl: Path, allowed: frozenset[str] | None = None) -> dict:
    counts, _ = train_shape(train_jsonl, allowed)
    ours = [OWN + len(apps) for slots in doc.values() for apps in slots.values()]
    q = lambda xs, p: sorted(xs)[min(len(xs) - 1, int(p * len(xs)))]
    shape = lambda xs: {"mean": round(statistics.fmean(xs), 1), "p10": q(xs, 0.1), "p50": q(xs, 0.5), "p90": q(xs, 0.9), "max": max(xs)}
    used = Counter(a for slots in doc.values() for apps in slots.values() for a in apps)
    return {"train": shape(counts), "set": shape(ours), "slots": len(ours), "distinct_distractors": len(used), "top": used.most_common(8)}


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
