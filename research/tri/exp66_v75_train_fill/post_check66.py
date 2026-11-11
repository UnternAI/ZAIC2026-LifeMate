from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from post_check import META, LeakGate, f1, jl, key_of, load_packet


MAX_CHARS = int(1024 * 3.5)


def sentences(th: str):
    return [s for s in re.split(r"(?<=[.!?\n])\s+", th.strip()) if s.strip()]


TRIVIAL = 40
DONE_END = re.compile(r"\bdone\.?\s*$", re.I)


if __name__ == "__main__":
    main()
