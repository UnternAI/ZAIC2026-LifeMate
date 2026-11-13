from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from authored_regrade_rc2 import canonical_row
from authored_regrade_rc2 import rows_as_regraded


def read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def text_of(row: dict) -> str:
    return "".join(t for t, _ in row["segments"])


MASKED = ("_action_only", "_response_only")


def is_masked(row: dict) -> bool:
    group = str(row.get("group") or "")
    return group in ("action_only", "response_only") or group.endswith(MASKED)


def same_step(full: dict, gold: dict, other: dict) -> bool:

    if not is_masked(other):
        return text_of(full) == text_of(other)
    action = text_of(gold).rsplit("</think>", 1)[1]
    return other["segments"][0][0] == gold["segments"][0][0] and other["segments"][-1][0] == action and text_of(other) == gold["segments"][0][0] + "\n</think>" + action


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
