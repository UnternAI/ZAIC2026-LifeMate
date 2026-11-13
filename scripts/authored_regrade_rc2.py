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

DOUBLE_PERIOD = re.compile(r'(?<!\.)\.\.(?=", "parameters": \{)')


def single_period(prompt: str) -> tuple[str, int]:

    found = TOOLS.search(prompt)
    if not found:
        return prompt, 0
    block, n = DOUBLE_PERIOD.subn(".", found.group(1))
    return prompt[: found.start(1)] + block + prompt[found.end(1) :], n


def schema_order(prompt: str) -> dict[str, list[str]]:

    found = TOOLS.search(prompt)
    out: dict[str, list[str]] = {}
    for line in found.group(1).splitlines() if found else ():
        if line.strip():
            fn = json.loads(line).get("function") or {}
            out[fn.get("name", "")] = list(((fn.get("parameters") or {}).get("properties")) or {})
    return out


def reorder_calls(text: str, order: dict[str, list[str]], by: str = "schema") -> tuple[str, int]:

    changed = 0

    def fix(m: re.Match) -> str:
        nonlocal changed
        head, name, body, tail = m.group(1), m.group(2).strip(), m.group(3), m.group(4)
        blocks = [(p.group(1), p.group(0)) for p in PARAM.finditer(body)]
        if "".join(b for _, b in blocks) != body or (by == "schema" and name not in order):
            return m.group(0)
        if by == "sorted":
            ranked = sorted(enumerate(blocks), key=lambda x: (x[1][0], x[0]))
        else:
            props = order[name]
            ranked = sorted(enumerate(blocks), key=lambda x: (props.index(x[1][0]) if x[1][0] in props else len(props), x[0]))
        new = "".join(b for _, (_, b) in ranked)
        changed += new != body
        return head + new + tail

    return CALL.sub(fix, text), changed


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
