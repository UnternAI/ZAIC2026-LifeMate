from __future__ import annotations

import argparse
import collections
import copy
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "src"))
import gen_stress as v0
from tempo import at, iso, say_day, say_dur, say_time, say_when


def tail(rng, s):
    return v0.tail(rng, s)


def plate(rng):
    return f"{rng.randrange(29, 99)}{rng.choice('ABCDEFGH')}-{rng.randrange(100, 999)}.{rng.randrange(10, 99)}"


if __name__ == "__main__":
    main()
