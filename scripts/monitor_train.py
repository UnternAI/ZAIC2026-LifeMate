from __future__ import annotations

import argparse
import html
import json
import math
import re
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read(vol, path: str) -> str | None:
    try:
        return b"".join(vol.read_file(path)).decode("utf-8", "replace")
    except Exception:
        return None


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def smooth(points: list[tuple[float, float]], k: int = 10) -> list[tuple[float, float]]:

    out, buf = [], []
    for x, y in points:
        if finite(y):
            buf = (buf + [y])[-k:]
            out.append((x, sum(buf) / len(buf)))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
