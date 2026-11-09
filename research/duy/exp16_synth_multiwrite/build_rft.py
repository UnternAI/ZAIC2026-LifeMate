from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

END = "<|im_end|>"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def lang(text: str) -> str:
    letters = sum(ch.isalpha() for ch in text) or 1
    return "vi" if len(VI.findall(text)) / letters > 0.03 else "en"


if __name__ == "__main__":
    main()
