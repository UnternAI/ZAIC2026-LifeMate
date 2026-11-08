from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from calctool import calc

O = REPO / "outputs" / "duy_exp12"
ISO_IN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?")


def offset_expr(base: str, d: timedelta) -> str | None:
    m = d.total_seconds() / 60
    if m == 0 or m != int(m):
        return None
    m = int(m)
    sign, a = ("+" if m > 0 else "-"), abs(m)
    if a % (24 * 60) == 0 and a // (24 * 60) <= 14:
        return f"{base} {sign} days({a // (24 * 60)})"
    if a <= 720 and a % 5 == 0:
        return f"{base} {sign} hours({a // 60})" if a % 60 == 0 else f"{base} {sign} minutes({a})"
    return None


if __name__ == "__main__":
    main()
