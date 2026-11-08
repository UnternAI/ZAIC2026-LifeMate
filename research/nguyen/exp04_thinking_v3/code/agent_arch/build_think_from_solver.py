from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import sys
from pathlib import Path

P = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(P / "Competition/analysis/scripts"))
from common import tools_by_name

from .data import read_jsonl
from .task_taxonomy import classify


def degenerate(reason: str) -> bool:
    r = reason.strip()
    return not r or r.startswith("{") or '"calls"' in r


def scalars(o, acc):
    if isinstance(o, dict):
        for v in o.values():
            scalars(v, acc)
    elif isinstance(o, list):
        for v in o:
            scalars(v, acc)
    elif isinstance(o, (str, int, float)) and not isinstance(o, bool) and len(str(o)) >= 3:
        acc.add(str(o))
    return acc


if __name__ == "__main__":
    main()
