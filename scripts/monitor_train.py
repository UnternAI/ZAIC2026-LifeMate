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


if __name__ == "__main__":
    raise SystemExit(main())
