from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from calctool import calc

O = REPO / "outputs" / "duy_exp12"
ISO_IN = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?")


def durations(text: str) -> set[int]:

    return set(phrases(text))


def offset_expr(base: str, minutes: int, sign: int) -> str:
    unit = ("days", minutes // 1440) if minutes % 1440 == 0 else ("hours", minutes // 60) if minutes % 60 == 0 \
        else ("minutes", minutes)
    return f"{base} {'+' if sign > 0 else '-'} {unit[0]}({unit[1]})"


def derive(V: str, now: str, request: str, bases: list[str]) -> tuple[str, str] | None:
    r = derive_with_info(V, now, request, bases)
    return None if r is None else (r[0], r[1])


if __name__ == "__main__":
    main()
