from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
O = REPO / "outputs" / "duy_exp14"


HEDGE = re.compile(r"\b(maybe|perhaps|probably|i think|i guess|might be)\b", re.I)
ID_RE = re.compile(r"\b[a-z]{1,16}_[a-z0-9_]*\d[a-z0-9_]*\b")


MAX_WORDS = 90


def key_of(r: dict) -> str:
    return f"{r['kind']}|{r['track']}|{r['id']}|{r['round']}"


def split_target(t: str) -> tuple[str, str]:
    think, _, action = t.partition("\n</think>")
    return think, action


def vi_share(text: str) -> float:
    letters = [c for c in text.lower() if c.isalpha()]
    return sum(c in VI_MARKS for c in letters) / len(letters) if letters else 0.0


def read_jsonl(path: Path) -> list[dict]:

    out = []
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


def sentences(t: str) -> list[str]:
    return [x for x in re.split(r"(?<=[.!?])\s+", t.strip()) if x]


if __name__ == "__main__":
    main()
