from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

RQ = None


def f1(a, b) -> float:
    a, b = str(a).lower().split(), str(b).lower().split()
    if not a or not b:
        return float(a == b)
    c = sum((Counter(a) & Counter(b)).values())
    if not c:
        return 0.0
    p, r = c / len(b), c / len(a)
    return 2 * p * r / (p + r)


def behaviour(calls) -> str:
    if not calls:
        return "empty"
    return "ask" if any(c["name"] == "sys.ask_missing_info" for c in calls) else "act"


if __name__ == "__main__":
    main()
