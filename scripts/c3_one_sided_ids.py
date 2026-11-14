from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

from common.env import load_samples
from modules.datagen.sources.base import Rejection
from modules.datagen.sources.curriculum.splits import read_id_list
from modules.datagen.sources.synthetic.c3_selection import (
    load_train_catalog,
    protected_ids,
    select_app,
)


def spread(
    rows: list[tuple[str, str, str]], n: int | None, seed: int
) -> list[tuple[str, str, str]]:

    if n is None:
        return sorted(rows)
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in sorted(rows):
        buckets[row[2]].append(row)
    tools = sorted(buckets)
    rng.shuffle(tools)
    for tool in tools:
        rng.shuffle(buckets[tool])
    out = []
    while tools and len(out) < n:
        for tool in tools[:]:
            if len(out) == n:
                break
            out.append(buckets[tool].pop())
            if not buckets[tool]:
                tools.remove(tool)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("write_side", "read_side"), required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int, default=1611)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.n is not None and args.n < 0:
        parser.error("--n must be non-negative")
    excluded = set(protected_ids())
    for path in args.exclude:
        excluded.update(read_id_list(path))
    catalog, rows, rejected = load_train_catalog(), [], Counter()
    for sample in load_samples("train"):
        if sample["id"] in excluded:
            continue
        selection = select_app(sample, catalog, args.side)
        if isinstance(selection, Rejection):
            rejected.update(selection.reasons)
        else:
            rows.append((sample["id"], selection.shape, selection.last_write))
    chosen = spread(rows, args.n, args.seed)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(
            "".join(sid + "\n" for sid, _, _ in chosen), encoding="utf-8"
        )
    for row in chosen:
        print("\t".join(row))
    print(
        json.dumps(
            {
                "side": args.side,
                "eligible": len(rows),
                "selected": len(chosen),
                "by_shape": dict(sorted(Counter(row[1] for row in rows).items())),
                "rejected": dict(sorted(rejected.items())),
            }
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
