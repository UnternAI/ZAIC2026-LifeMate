from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from attribute import DONE, REVIEW, has
from build_v7 import split

ID = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)*_[a-z]*\d[a-z0-9]*\b")


def english(th: str) -> bool:
    letters = [c for c in th if c.isalpha()]
    return bool(letters) and sum(c.isascii() for c in letters) / len(letters) >= 0.85


if __name__ == "__main__":
    main()
