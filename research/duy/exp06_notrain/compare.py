from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def mean(xs) -> float:
    return 100 * sum(xs) / len(xs) if xs else float("nan")


def boot(d: list[float], n: int = 10000, seed: int = 0) -> tuple[float, float, float]:
    rng = random.Random(seed)
    k = len(d)
    ms = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(n))
    return 100 * ms[int(0.025 * n)], 100 * ms[int(0.975 * n)], sum(m > 0 for m in ms) / n


if __name__ == "__main__":
    main()
