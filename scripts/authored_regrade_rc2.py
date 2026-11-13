from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from authored_action_only_rows import split_row

TOOLS = re.compile(r"<tools>\n(.*?)\n</tools>", re.S)

PARAM = re.compile(r"<parameter=([^>\n]+)>\n.*?\n</parameter>\n", re.S)

STOCK_CLOSING = re.compile(r"^(?:nothing|no (?:other|further|more))\b.*\bremains?\b|^all (?:parts|tasks) .*\b(?:are|is) done\b")
STOCK_KEY = "nothing remains (stock ending)"


def schema_order(prompt: str) -> dict[str, list[str]]:

    found = TOOLS.search(prompt)
    out: dict[str, list[str]] = {}
    for line in found.group(1).splitlines() if found else ():
        if line.strip():
            fn = json.loads(line).get("function") or {}
            out[fn.get("name", "")] = list(((fn.get("parameters") or {}).get("properties")) or {})
    return out


def reorder_calls(text: str, order: dict[str, list[str]]) -> tuple[str, int]:

    changed = 0

    def fix(m: re.Match) -> str:
        nonlocal changed
        head, name, body, tail = m.group(1), m.group(2).strip(), m.group(3), m.group(4)
        blocks = [(p.group(1), p.group(0)) for p in PARAM.finditer(body)]
        if "".join(b for _, b in blocks) != body or name not in order:
            return m.group(0)
        props = order[name]
        ranked = sorted(enumerate(blocks), key=lambda x: (props.index(x[1][0]) if x[1][0] in props else len(props), x[0]))
        new = "".join(b for _, (_, b) in ranked)
        changed += new != body
        return head + new + tail

    return CALL.sub(fix, text), changed


def canonical_row(row: dict) -> tuple[dict, dict]:

    segments = row["segments"]
    order = schema_order(segments[0][0])
    new_segments, calls = [], [0, 0]
    for i, (text, flag) in enumerate(segments):
        fixed, n = reorder_calls(text, order)
        calls[1 if flag else 0] += n
        new_segments.append([fixed, flag])
    out = dict(row)
    prefix = f"{row.get('source') or 'authored'}_"
    if not str(row["id"]).startswith(prefix):
        out["id"] = prefix + str(row["id"])
    out["segments"] = new_segments
    return out, {"prompt_calls": calls[0], "target_calls": calls[1]}


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
