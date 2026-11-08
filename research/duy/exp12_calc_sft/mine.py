from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from common.env import load_catalog
from graft_v5d import USER_TURN, xml_calls

ISO = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2})?([+-]\d{2}:\d{2}|Z)?)?$")
HHMM = re.compile(r"^\d{1,2}:\d{2}$")
NUM = re.compile(r"^-?\d+(\.\d+)?$")


def kind_of(v: str) -> str | None:
    if ISO.match(v) or HHMM.match(v):
        return "time"
    if NUM.match(v) and v not in ("0", "1"):
        return "number"
    return None


def literal(v: str, kind: str, prompt: str) -> bool:
    if v in prompt:
        return True
    if kind == "number":
        n = float(v)
        if n == int(n):
            for s in (f"{int(n):,}", f"{int(n):,}".replace(",", ".")):
                if s in prompt:
                    return True
    return False


if __name__ == "__main__":
    main()
