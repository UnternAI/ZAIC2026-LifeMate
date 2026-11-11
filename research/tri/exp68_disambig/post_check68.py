import argparse
import collections
import json
import re
from pathlib import Path


TWO = re.compile(r"\b(two|both|2)\b|\bhai\b", re.I)


MAX_CHARS = int(1024 * 3.5)


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def sentences(t):
    return [s for s in re.split(r"(?<=[.!?\n])\s+", t.strip()) if s.strip()]


if __name__ == "__main__":
    main()
