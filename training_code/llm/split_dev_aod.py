from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, default=ROOT / "configs/holdout_0.txt")
    a = ap.parse_args(argv)
    lines = a.data.read_text(encoding="utf-8").splitlines()
    rows = [json.loads(x) for x in lines]
    hold = set(a.holdout.read_text(encoding="utf-8").split())
    if any(r["id"] in hold for r in rows):
        raise SystemExit("holdout_0 id in the data")
    by_id = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_id[r["id"]].append(i)
    strata = collections.defaultdict(list)
    for sid, idx in by_id.items():
        fam = sid.split("_", 1)[0]
        has_ask = any(rows[i]["behaviour"] == "ask" for i in idx)
        strata[(fam, has_ask)].append(sid)
    rank = lambda sid: hashlib.sha256(f"{a.seed}:{sid}".encode()).hexdigest()
    dev_ids = set()
    for key, ids in sorted(strata.items()):
        ids.sort(key=rank)
        dev_ids.update(ids[: max(1, round(len(ids) * a.frac))])
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.data.stem
    sides = {"train": [], "dev": []}
    for x, r in zip(lines, rows):
        sides["dev" if r["id"] in dev_ids else "train"].append((x, r))
    report = {"source": a.data.name, "frac": a.frac, "seed": a.seed, "dev_ids": sorted(dev_ids)}
    for side, items in sides.items():
        p = a.out / f"{stem}_{side}.jsonl"
        data = "".join(x + "\n" for x, _ in items).encode("utf-8")
        p.write_bytes(data)
        rs = [r for _, r in items]
        report[side] = {"file": p.name, "rows": len(rs), "samples": len({r["id"] for r in rs}),
                        "sha256": hashlib.sha256(data).hexdigest(),
                        "behaviour": dict(collections.Counter(r["behaviour"] for r in rs).most_common()),
                        "source": dict(collections.Counter(r["source"] for r in rs).most_common()),
                        "group": dict(collections.Counter(r["group"] for r in rs).most_common())}
    (a.out / "split.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "dev_ids"}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
