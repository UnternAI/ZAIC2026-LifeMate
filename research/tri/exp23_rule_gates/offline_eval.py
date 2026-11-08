from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE.parents[2]))


def boot(a, b, n=5000):
    rnd, d = random.Random(0), [x - y for x, y in zip(a, b)]
    bs = sorted(100 * sum(d[rnd.randrange(len(d))] for _ in d) / len(d) for _ in range(n))
    return f"{100 * sum(d) / len(d):+.2f} [{bs[int(.025 * n)]:+.2f}..{bs[int(.975 * n)]:+.2f}]"


if __name__ == "__main__":
    main()
