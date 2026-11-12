from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from pathlib import Path


def versions(family_dir: Path) -> list[int]:
    return sorted(int(v.name[1:]) for v in family_dir.iterdir() if v.is_dir() and v.name[1:].isdigit())


def _differs(a: Path, b: Path) -> bool:
    if a.is_file() != b.is_file():
        return True
    return a.is_file() and a.read_bytes() != b.read_bytes()


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tickets")
    t.add_argument("--root", required=True, type=Path)
    t.add_argument("--feedback", required=True, type=Path)
    t.add_argument("--dry-run", action="store_true")
    t.set_defaults(fn=cmd_tickets)
    c = sub.add_parser("changed")
    c.add_argument("--root", required=True, type=Path)
    c.add_argument("--family", required=True)
    c.add_argument("--version", required=True, type=int)
    c.set_defaults(fn=cmd_changed)
    args = ap.parse_args(argv[1:])
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
