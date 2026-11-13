from __future__ import annotations

import argparse
import json
import re
import shutil
import statistics
import sys
from collections import Counter
from pathlib import Path

OLD_SPEECH = re.compile(r"^(main|alt_whisper|diff):", re.M)
DUAL_SPEECH = re.compile(r"^(gipformer|whisper):", re.M)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def pct(n: int, d: int) -> str:
    return f"{100 * n / d:.0f} %" if d else "-"


def _jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _reply(row: dict) -> str:

    last = str(((row.get("segments") or [[""]])[-1] or [""])[0])
    return last.rsplit("</think>", 1)[-1].replace("<|im_end|>", "").strip()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
