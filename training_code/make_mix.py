from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


def read(path: Path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if line.strip():
                r = json.loads(line)
                if "id" not in r or "segments" not in r:
                    sys.exit(f"{path}:{n}: a row needs 'id' and 'segments'")
                rows.append(r)
    return rows


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def mix_of(rows):
    return {k: dict(sorted(Counter(str(r.get(k)) for r in rows).items())) for k in ("behaviour", "source", "group")}


def pick_replay(rows, frac: float | None, n_rows: int | None, seed: int):
    by_id = {}
    for r in rows:
        by_id.setdefault(str(r["id"]), []).append(r)
    want = n_rows if n_rows is not None else frac * len(rows)
    order = sorted(by_id, key=lambda s: hashlib.sha256(f"{seed}|{s}".encode()).hexdigest())
    out, n = [], 0
    for s in order:
        if n >= want:
            break
        out.extend(by_id[s]); n += len(by_id[s])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--new", type=Path, nargs="+", required=True, help="new rows (all are kept)")
    ap.add_argument("--replay", type=Path, help="old training rows to replay a share of")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--replay-frac", type=float, help="share of the replay file's rows, e.g. 0.5")
    g.add_argument("--replay-rows", type=int, help="about this many replay rows (whole sessions)")
    ap.add_argument("--exclude", type=Path, nargs="*", default=[], help="dev / holdout files whose ids must not be trained")
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.replay and a.replay_frac is None and a.replay_rows is None:
        sys.exit("--replay needs --replay-frac or --replay-rows")
    if a.replay_frac is not None and not 0 < a.replay_frac <= 1:
        sys.exit("--replay-frac must be in (0, 1]")

    banned = {str(r["id"]) for p in a.exclude for r in read(p)}
    new = [r for p in a.new for r in read(p)]
    leak = sorted({str(r["id"]) for r in new} & banned)
    if leak:
        sys.exit(f"{len(leak)} new-row ids are in --exclude files (dev / holdout), e.g. {leak[:5]}")
    old = [r for r in read(a.replay) if str(r["id"]) not in banned] if a.replay else []
    replay = pick_replay(old, a.replay_frac, a.replay_rows, a.seed) if old else []
    rows = new + replay

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man = {"out": str(a.out), "sha256": sha256(a.out), "rows": len(rows), "new_rows": len(new), "replay_rows": len(replay),
           "replay_sessions": len({str(r["id"]) for r in replay}), "replay_pool_rows": len(old),
           "replay_frac": a.replay_frac, "replay_rows_target": a.replay_rows, "seed": a.seed,
           "inputs": {str(p): sha256(p) for p in a.new + ([a.replay] if a.replay else []) + a.exclude},
           "excluded_ids": len(banned), "mix_new": mix_of(new), "mix_replay": mix_of(replay), "mix_all": mix_of(rows)}
    Path(str(a.out) + ".manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{a.out}: {len(rows)} rows = {len(new)} new + {len(replay)} replay ({man['replay_sessions']} sessions); "
          f"behaviour {man['mix_all']['behaviour']}; sha256 {man['sha256'][:16]}")
    return man


if __name__ == "__main__":
    main()
