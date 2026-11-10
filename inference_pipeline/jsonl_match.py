from __future__ import annotations

import json
import sys
from pathlib import Path


def _load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def scored_match(left: Path, right: Path) -> tuple[bool, str]:
    a = _load(Path(left))
    b = _load(Path(right))
    if len(a) != len(b):
        return False, f"line count {len(a)} != {len(b)}"
    time_diffs = 0
    for index, (row_a, row_b) in enumerate(zip(a, b)):
        if (
            row_a.get("id") != row_b.get("id")
            or row_a.get("tool_calls") != row_b.get("tool_calls")
            or row_a.get("state_hash") != row_b.get("state_hash")
        ):
            return False, f"line {index} id/tool_calls/state_hash differ ({row_a.get('id')!r})"
        if row_a.get("time") != row_b.get("time"):
            time_diffs += 1
    return True, f"{len(a)} rows match; time differs on {time_diffs} rows"


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 2:
        print("usage: python -m inference_pipeline.jsonl_match <a.jsonl> <b.jsonl>", file=sys.stderr)
        return 2
    ok, message = scored_match(Path(args[0]), Path(args[1]))
    print(message)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
