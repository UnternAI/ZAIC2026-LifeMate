from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

TRACKS = ("text", "asr")
ROLE = re.compile(r"-([a-z]\d+)$")
OLD_FORM = re.compile(r"^(main|alt_whisper|diff):", re.M)
DUAL_FORM = re.compile(r"^(gipformer|whisper):", re.M)


def _rows(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def speech_form(blocks: list[str]) -> str:

    if not blocks:
        return "none"
    if any(OLD_FORM.search(b) for b in blocks):
        return "diff_v1"
    return "agree_or_dual_v1"


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
