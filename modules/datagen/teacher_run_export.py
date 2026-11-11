from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]


def _pct(values, p):
    values = sorted(values)
    return values[min(len(values) - 1, int(round(p / 100 * (len(values) - 1))))] if values else None


def _reasoning_tokens(row):
    usage = ((row.get('response') or {}).get('usage') or {})
    return (usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
