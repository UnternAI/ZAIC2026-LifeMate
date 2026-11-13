from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

ASK = "sys.ask_missing_info"
MASK_GROUPS = ("action_only", "response_only")

ID_HEAD = "authored_"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lines(path: Path) -> list[str]:
    return [x for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--set", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--force", action="store_true", help="replace an existing output folder")
    ap.add_argument("--report", action="append", default=[], metavar="NAME=FILE",
                    help="a report to keep in <out>/reports/ (e.g. trainer_check.json=<output of authored_trainer_check.py>)")
    ap.add_argument("--limits", type=Path, action="append", default=[], help="text files, one known limit per line, printed in the README")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv[1:])
    if args.selftest:
        selftest()
        print("selftest ok")
        return 0
    if not args.set or not args.out:
        ap.error("--set and --out are required")
    pairs = [x.split("=", 1) for x in args.set]
    if any(len(p) != 2 or not re.fullmatch(r"[a-z0-9_]+", p[0]) for p in pairs) or len({p[0] for p in pairs}) != len(pairs):
        ap.error("--set takes distinct NAME=DIR pairs, NAME in [a-z0-9_]")
    out = args.out.resolve()
    if out.exists():
        if not args.force:
            raise SystemExit(f"{out} exists; pass --force to replace it")
        shutil.rmtree(out)
    attach = {n: Path(f) for n, f in (x.split("=", 1) for x in args.report)}
    limits = [x.strip() for f in args.limits for x in f.read_text(encoding="utf-8").splitlines() if x.strip()]
    result = build([load_set(name, Path(d).resolve()) for name, d in pairs], out, attach, limits)
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
