from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from datetime import datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tempo import at, iso, say_dur, say_time, say_when, say_day


def rnow(rng):

    if rng.random() < 0.25:
        d = rng.choice([datetime(2026, 10, 31), datetime(2026, 11, 30), datetime(2026, 12, 31), datetime(2026, 11, 29)])
    else:
        d = datetime(2026, 10, 1) + timedelta(days=rng.randrange(0, 90))
    return at(d, rng.randrange(7, 23), rng.randrange(0, 12) * 5)


def tail(rng, s):
    f = rng.choice(FILL)
    return (s.rstrip(".") + (" " + f if f else "") + ".").replace(" .", ".")


def mins(rng, choices):
    return rng.choice(choices)


def future_slot(rng, now, day_off=None, h_range=(8, 21)):
    d = now + timedelta(days=day_off if day_off is not None else rng.choice([0, 1, 1, 2, 3, 5, 8]))
    for _ in range(50):
        t = at(d, rng.randrange(*h_range), rng.choice([0, 0, 15, 30, 30, 45, 10, 20, 40, 50]))
        if t > now + timedelta(minutes=30):
            return t
    return at(now + timedelta(days=1), 9, 0)


def distractors(rng, day, avoid_title, k=2):
    out = []
    for t in rng.sample([x for x in TITLES if x != avoid_title], k):
        s = at(day, rng.randrange(7, 21), rng.choice([0, 30]))
        out.append((t, s, s + timedelta(minutes=rng.choice([30, 60, 90]))))
    return out


if __name__ == "__main__":
    main()
