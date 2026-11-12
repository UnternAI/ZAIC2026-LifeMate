from __future__ import annotations

import argparse
import json
import shutil
import sqlite3
import sys
from pathlib import Path


def versions(family_dir: Path) -> list[int]:
    return sorted(int(v.name[1:]) for v in family_dir.iterdir() if v.is_dir() and v.name[1:].isdigit())


def _blob(run: Path, sha: str | None) -> dict | None:
    path = run / "blobs" / (sha or "")[:2] / (sha or "")
    return json.loads(path.read_text(encoding="utf-8")) if sha and path.is_file() else None


def attempt_calls(run_dir: str | None, attempts: list[str]) -> dict[str, list[dict]]:

    if not run_dir:
        return {}
    run = Path(run_dir)
    ledger = run / "ledger.sqlite"
    if not ledger.is_file():
        return {}
    out: dict[str, list[dict]] = {}
    con = sqlite3.connect(f"file:{ledger}?mode=ro", uri=True)
    try:
        for attempt in attempts:
            row = con.execute("SELECT rollout_sha FROM attempts WHERE attempt_id = ?", (attempt,)).fetchone()
            rollout = _blob(run, row[0]) if row else None
            if rollout:
                out[attempt] = [t["call"] for t in rollout.get("turns") or () if t.get("call") and t.get("result") is not None]
    finally:
        con.close()
    return out


def solver_extra_tools(t: dict) -> set[str]:

    evidence = t.get("evidence") or {}
    solver = attempt_calls(evidence.get("run_dir"), list(evidence.get("attempts") or ()))
    gold = gold_calls(evidence.get("run_dir"), t.get("plan_id"), list(t.get("cases") or ()))
    gold_tools = {c.get("name") for calls in gold.values() for c in calls}
    return {c.get("name") for calls in solver.values() for c in calls} - gold_tools - {"sys.ask_missing_info"}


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
