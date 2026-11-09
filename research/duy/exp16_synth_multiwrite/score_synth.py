from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


if __name__ == "__main__":
    main()
