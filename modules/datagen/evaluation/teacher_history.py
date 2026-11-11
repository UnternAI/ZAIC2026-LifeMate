from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def _pct(values, p):
    values = sorted(values)
    return (
        values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))]
        if values
        else None
    )


def _reasoning_tokens(row):
    usage = (row.get("response") or {}).get("usage") or {}
    return (usage.get("completion_tokens_details") or {}).get("reasoning_tokens")


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description=inspect_teacher_history.__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    out = external_report_path(args.source, args.out)
    report = inspect_teacher_history(args.source)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False))
    return 0
