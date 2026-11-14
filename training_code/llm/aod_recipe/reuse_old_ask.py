from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ASK = re.compile(r"<function=sys\.ask_missing_info>\s*<parameter=tool_name>\s*(.*?)\s*</parameter>\s*<parameter=params>\s*(.*?)\s*</parameter>", re.S)


WORD = re.compile(r"[^\W\d_]+")


def jl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def norm(t):
    return " ".join(unicodedata.normalize("NFC", t or "").lower().split())


def ungrounded(think, visible):
    v = norm(visible)
    vw = set(WORD.findall(v))
    bad = [q for q in (x or y for x, y in QUOTE.findall(think)) if norm(q) not in v]
    return bad + sorted({w for w in WORD.findall(norm(think)) if VI.search(w) and w not in vw})


if __name__ == "__main__":
    sys.exit(main())
