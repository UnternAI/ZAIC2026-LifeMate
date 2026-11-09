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


def say_count(n, unit):
    return f"{n} {unit}"


def say_item(n, unit, phrase):

    return f"{n} {phrase}" if phrase.startswith(unit + " ") else f"{n} {unit} {phrase}"


def mk_goods(rng, fams):

    out, pick = [], {}
    used = set()
    for kw, items in fams:
        for title, brand, price, unit, phrase in items:
            gid = f"gd_{rng.randrange(100, 999)}"
            while gid in used:
                gid = f"gd_{rng.randrange(100, 999)}"
            used.add(gid)
            out.append({"id": gid, "title": title, "brand": brand, "price": price, "unit": unit})
            pick[(kw, title)] = (gid, price, unit, phrase)
    rng.shuffle(out)
    return out, pick


def mk_produce(rng, fams):
    out, pick, used = [], {}, set()
    for kw, items in fams:
        for label, kind, price, phrase in items:
            pid = f"pr_{rng.randrange(10, 99)}{rng.choice('abcdefgh')}"
            while pid in used:
                pid = f"pr_{rng.randrange(10, 99)}{rng.choice('abcdefgh')}"
            used.add(pid)
            out.append({"id": pid, "label": label, "kind": kind, "price_per_kg": price})
            pick[(kw, label)] = (pid, price, phrase)
    rng.shuffle(out)
    return out, pick


def qm_items(rng, k):

    fams = rng.sample(GOODS, k + 2)
    goods, pick = mk_goods(rng, fams)
    lines = []
    for kw, items in fams[:k]:
        title, brand, price, unit, phrase = rng.choice(items)
        gid = pick[(kw, title)][0]
        lines.append((kw, gid, rng.choice([1, 1, 2, 2, 3, 4]), unit, phrase, price))
    return goods, lines


def gg_items(rng, k):
    fams = rng.sample(PRODUCE, k + 2)
    produce, pick = mk_produce(rng, fams)
    lines = []
    for kw, items in fams[:k]:
        label, kind, price, phrase = rng.choice(items)
        kg, phs = rng.choice(KG)
        lines.append((kw, pick[(kw, label)][0], kg, rng.choice(phs), phrase))
    return produce, lines


if __name__ == "__main__":
    main()
