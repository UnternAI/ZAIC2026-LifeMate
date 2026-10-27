from __future__ import annotations

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lifemate.textnorm import key, norm


def tokens(text):
    return tuple(key(t) for t in norm(text))


def is_near(left, right, threshold):
    if left == right:
        return True
    if min(len(left), len(right)) < 4:
        return False
    if 2 * min(len(left), len(right)) / (len(left) + len(right)) < threshold:
        return False

    shared = sum((Counter(left) & Counter(right)).values())
    if 2 * shared / (len(left) + len(right)) < threshold:
        return False
    return SequenceMatcher(None, left, right, autojunk=False).ratio() >= threshold


if __name__ == "__main__":
    main()
