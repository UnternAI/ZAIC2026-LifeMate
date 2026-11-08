from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from lifemate.agent import Agent, AgentConfig
from lifemate.data import load_catalog, load_split, user_audio_paths
from lifemate.spoken import to_spoken
from lifemate.textnorm import norm


def ed(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def oracle_gain(us, tn, block, gold_text):

    g = tn.norm(gold_text)
    main = block["tokens"]["main"]
    choice = {sl["id"]: "main" for sl in block["slots"]}

    def build():
        res, pos = [], 0
        for sl in block["slots"]:
            res += main[pos:sl["start"]] + sl["options"][choice[sl["id"]]].split()
            pos = sl["end"]
        return res + main[pos:]
    base = best = ed(g, main)
    for sl in block["slots"]:
        choice[sl["id"]] = "alt_whisper"
        e = ed(g, build())
        if e < best:
            best = e
        else:
            choice[sl["id"]] = "main"
    return base - best


if __name__ == "__main__":
    main()
