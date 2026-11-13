from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.0f} %" if d else "-"


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
