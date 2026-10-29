from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lifemate.textnorm import key, norm


def tokens(text):
    return tuple(key(t) for t in norm(text))


def is_near(left, right, threshold):
    if left == right:
        return True
    if min(len(left), len(right)) < 4:
        return False
    if 2 * min(len(left), len(right)) / (len(left) + len(right)) < threshold:
        return False

    shared = sum((Counter(left) & Counter(right)).values())
    if 2 * shared / (len(left) + len(right)) < threshold:
        return False
    return SequenceMatcher(None, left, right, autojunk=False).ratio() >= threshold


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--protected-ids", type=Path, action="append", required=True)
    ap.add_argument("--out-train", type=Path, required=True)
    ap.add_argument("--out-dev", type=Path, required=True)
    ap.add_argument("--dev-count", type=int, default=200)
    ap.add_argument("--near-threshold", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if not 0.5 < a.near_threshold <= 1 or a.dev_count < 0:
        ap.error("near-threshold must be in (0.5, 1]; dev-count must be >= 0")
    protected_ids = set().union(*(set(p.read_text(encoding="utf-8").split()) for p in a.protected_ids))
    refs = set()
    with (a.root / "train/train.jsonl").open(encoding="utf-8") as f:
        for x in map(json.loads, f):
            if x["id"] in protected_ids:
                refs.add(tokens(x["audio_text"]))
                refs.update(tokens(h["audio_text"]) for h in x["history"] if h.get("role") == "user")
    if not refs:
        raise ValueError("No protected train references found")
    accepted, seen, excluded, duplicate, empty, total = [], [], 0, 0, 0, 0
    with a.manifest.open(encoding="utf-8") as f:
        for r in map(json.loads, f):
            total += 1
            ts = tokens(r["spoken_text"])
            if not ts:
                empty += 1
                continue
            if any(is_near(ts, ref, a.near_threshold) for ref in refs):
                excluded += 1
                continue
            if any(is_near(ts, prev, a.near_threshold) for prev in seen):
                duplicate += 1
                continue
            path = (a.manifest.parent / r["audio_file"]).resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            accepted.append(dict(r, audio_file=str(path)))
            seen.append(ts)
    random.Random(a.seed).shuffle(accepted)
    if len(accepted) <= a.dev_count:
        raise ValueError(f"Only {len(accepted)} records remain; cannot reserve {a.dev_count} and train")
    for path, rows in [(a.out_dev, accepted[:a.dev_count]), (a.out_train, accepted[a.dev_count:])]:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(json.dumps({"source_rows": total, "protected_unique_utterances": len(refs),
                      "excluded_overlap": excluded, "excluded_duplicate": duplicate, "excluded_empty": empty,
                      "extra_train": len(accepted) - a.dev_count, "extra_dev": a.dev_count,
                      "near_threshold": a.near_threshold, "seed": a.seed}))


if __name__ == "__main__":
    main()
