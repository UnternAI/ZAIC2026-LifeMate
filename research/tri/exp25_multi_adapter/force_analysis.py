from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent / "src")]

ASK = "sys.ask_missing_info"


def load(p):
    return {r["id"]: r for r in map(json.loads, filter(str.strip, open(p, encoding="utf-8")))}


if __name__ == "__main__":
    main()
