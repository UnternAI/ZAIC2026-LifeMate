from __future__ import annotations

import argparse
import hashlib
import re
import sqlite3
import sys
from pathlib import Path

RUN = re.compile(r"^af_(?P<family>[a-z][a-z0-9_]+?)_(?P<tag>[a-z0-9]+)_v(?P<version>\d+)$")


def apps_digest(version_dir: Path) -> str:
    h = hashlib.sha256()
    for path in sorted((version_dir / "apps").glob("*.json")):
        h.update(path.name.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def finished(run: Path) -> bool:
    ledger = run / "ledger.sqlite"
    if not ledger.is_file():
        return False
    con = sqlite3.connect(f"file:{ledger}?mode=ro", uri=True)
    try:
        total, open_ = con.execute("SELECT COUNT(*), COALESCE(SUM(status != 'done'), 0) FROM slots").fetchone()
    finally:
        con.close()
    return bool(total) and not open_


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--runs-root", type=Path, default=Path("outputs"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv[1:])
    root = args.root.resolve()
    families = sorted(p.name for p in (root / "packs").iterdir() if p.is_dir())
    by_family: dict[str, list[tuple[int, Path]]] = {f: [] for f in families}
    for run in sorted(p for p in args.runs_root.iterdir() if p.is_dir() and p.name.startswith("af_")):

        for family in sorted(families, key=len, reverse=True):
            m = re.fullmatch(rf"af_{re.escape(family)}_([a-z0-9]+)_v(\d+)", run.name)
            if m:
                by_family[family].append((int(m.group(2)), run))
                break
    keep: list[Path] = []
    for family in families:
        versions = sorted(
            int(v.name[1:]) for v in (root / "packs" / family).iterdir() if v.is_dir() and v.name[1:].isdigit()
        )
        if not versions or not by_family[family]:
            continue
        digest = {v: apps_digest(root / "packs" / family / f"v{v}") for v in versions}
        solved = sorted({v for v, _ in by_family[family]})
        newest = max(solved)
        same_apps = {v for v in solved if digest.get(v) == digest.get(newest)}
        runs = [(v, r) for v, r in by_family[family] if v in same_apps]
        open_runs = [r.name for _, r in runs if not finished(r)]
        left_out = sorted(r.name for v, r in by_family[family] if v not in same_apps)
        keep += [r for _, r in runs if finished(r)]
        print(
            f"{family}: versions {versions}, solved {solved}, export v{sorted(same_apps)} "
            f"({sum(finished(r) for _, r in runs)} run(s))"
            + (f", unfinished {open_runs}" if open_runs else "")
            + (f", left out (other app files) {left_out}" if left_out else ""),
            file=sys.stderr,
        )
    lines = [str(r.resolve()) for r in sorted(keep)]
    out = args.out or root / "EXPORT_RUNS.txt"
    out.write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
