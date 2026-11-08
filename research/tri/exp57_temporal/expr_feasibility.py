from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from score_stress import ava

T = r"(\d{1,2})\s*[:h]\s*(\d{2})"


def mins(h, m):
    return int(h) * 60 + int(m)


if __name__ == "__main__":
    main()
