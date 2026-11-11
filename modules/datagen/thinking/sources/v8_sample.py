from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import re
import zipfile
from pathlib import Path

DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def stratum(r: dict) -> tuple[str, str]:
    return (r["source"] + ("/" + r["input"] if r["source"] == "train" else ""), r["kind"])


def tags(r: dict) -> set[str]:
    args = ((r.get("gold") or {}).get("arguments")) or {}
    t = set()
    if any(DATE.search(json.dumps(v, ensure_ascii=False)) for v in args.values()):
        t.add("date")
    if any(k in FREE and isinstance(v, str) and len(v) > 8 for k, v in args.items()):
        t.add("free_text")
    if r.get("hidden_words"):
        t.add("asr_hidden_words")
    return t


def _lines(p: Path) -> list[str]:
    return [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


if __name__ == "__main__":
    raise SystemExit(main())
