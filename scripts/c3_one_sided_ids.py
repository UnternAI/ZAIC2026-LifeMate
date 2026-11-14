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


def proportional(rows, n, seed):

    if n is None or n >= len(rows):
        return sorted(rows)
    if not rows or n == 0:
        return []
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in sorted(rows):
        buckets[row[2]].append(row)
    tools = sorted(buckets)
    rng.shuffle(tools)
    quotas = {t: n * len(buckets[t]) // len(rows) for t in tools}
    ranked = sorted(tools, key=lambda t: -(n * len(buckets[t]) % len(rows)))
    for t in ranked[:n - sum(quotas.values())]:
        quotas[t] += 1
    out = []
    for t in tools:
        rng.shuffle(buckets[t])
        out.extend(buckets[t][:quotas[t]])
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", choices=("write_side", "read_side"), required=True)
    parser.add_argument("--exclude", type=Path, action="append", default=[])
    parser.add_argument("--n", type=int)
    parser.add_argument("--seed", type=int, default=1611)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--history-first", type=int, default=0,
                        help="Take sessions with at least this many history items first.")
    parser.add_argument("--tool-distribution", choices=("balanced", "proportional"), default="balanced")
    parser.add_argument("--alias-table", type=Path,
                        help="Select only apps with fully approved, hash-verified semantic aliases.")
    args = parser.parse_args(argv)
    if args.n is not None and args.n < 0:
        parser.error("--n must be non-negative")
    if args.history_first < 0:
        parser.error("--history-first must be non-negative")
    excluded = set(protected_ids())
    for path in args.exclude:
        excluded.update(read_id_list(path))
    catalog, rows, rejected, long_history = load_train_catalog(), [], Counter(), set()
    approved = None
    if args.alias_table:
        from modules.datagen.world.semantic_alias import load_profile
        table = json.loads(args.alias_table.read_text())
        approved = {k for k, v in table["apps"].items() if v["disposition"] == "approved"}
        for app in approved:
            load_profile(args.alias_table, catalog, app, 0)
    for sample in load_samples("train"):
        if sample["id"] in excluded:
            continue
        selection = select_app(sample, catalog, args.side)
        if isinstance(selection, Rejection):
            rejected.update(selection.reasons)
        else:
            if approved is not None and selection.app not in approved:
                rejected.update(["c3:semantic_profile_not_approved"])
                continue
            rows.append((sample["id"], selection.shape, selection.last_write))
            if len(sample.get("history", [])) >= args.history_first:
                long_history.add(sample["id"])
    sampler = proportional if args.tool_distribution == "proportional" else spread
    preferred = [r for r in rows if r[0] in long_history]
    rest = [r for r in rows if r[0] not in long_history]
    chosen = sampler(preferred, args.n, args.seed)
    remaining = None if args.n is None else max(0, args.n - len(chosen))
    chosen += sampler(rest, remaining, args.seed)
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
                "selected_history_first": sum(r[0] in long_history for r in chosen),
                "history_first_min_items": args.history_first,
                "tool_distribution": args.tool_distribution,
                "by_shape": dict(sorted(Counter(row[1] for row in rows).items())),
                "rejected": dict(sorted(rejected.items())),
            }
        ),
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
