from __future__ import annotations

import argparse
import collections
import copy
import json
import random
import sys
from datetime import timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
import gen_stress as v0
from tempo import at, iso, say_day, say_time

PROFILE = v0.PROFILE


def rid(rng, prefix, used):
    while True:
        x = f"{prefix}_{rng.randrange(10, 9999)}"
        if x not in used:
            used.add(x)
            return x


def pick2(rng, pool):
    a, b = rng.sample(pool, 2)
    return a, b


if __name__ == "__main__":
    main()
