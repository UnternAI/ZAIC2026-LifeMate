from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--full", type=Path, required=True)
    ap.add_argument("--like", type=Path, required=True, help="split.json whose dev_ids are reused")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--holdout", type=Path, default=ROOT / "configs/holdout_0.txt")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    import modules.datagen.checks.teacher as TC

    like = json.loads(a.like.read_text(encoding="utf-8"))
    dev_ids = set(like.get("dev_ids") or like.get("dev") or [])
    if not dev_ids:
        raise SystemExit(f"{a.like}: no dev_ids")
    hold = set(a.holdout.read_text(encoding="utf-8").split())
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.full.stem
    tr, dv = a.out / f"{stem}_train.jsonl", a.out / f"{stem}_dev.jsonl"
    c, grp, evalt = collections.Counter(), collections.Counter(), 0
    with open(tr, "w", encoding="utf-8", newline="\n") as ft, open(dv, "w", encoding="utf-8", newline="\n") as fd, \
            open(a.full, encoding="utf-8") as fi:
        for line in fi:
            r = json.loads(line)
            if r["id"] in hold:
                raise SystemExit(f"{r['id']} is a holdout_0 id")
            comp = "".join(t for t, f in r["segments"] if f)
            evalt += bool(TC.EVAL_TALK.search(comp.split("</think>")[0] if "</think>" in comp else ""))
            masked = any(t == "\n</think>" and not f for t, f in r["segments"])
            grp[(r["group"], "mask" if masked else "thinking")] += 1
            (fd if r["id"] in dev_ids else ft).write(line if line.endswith("\n") else line + "\n")
            c["dev" if r["id"] in dev_ids else "train"] += 1
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    res = {"rows": dict(c), "dev_ids": len(dev_ids), "eval_talk_rows_left": evalt,
           "groups": {f"{g}/{m}": n for (g, m), n in sorted(grp.items())},
           "sha256": {"full": sha(a.full), "train": sha(tr), "dev": sha(dv)}}
    json.dump({"dev_ids": sorted(dev_ids), "source": str(a.like), **res}, open(a.out / "split.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
