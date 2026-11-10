from __future__ import annotations


import sys

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys


PKT = OUT/'packet'

K, THINK_CAP = 8, 1024
SUBSETS = ('text', 'asr')
PRICE_PEAK = {k: 2 * v for k, v in PRICE_OFFPEAK.items()}
MAX_USD = 9.0
CHUNK_STEPS = 100


def sk(key, i):
    return f'{key}__s{i}'


def steps(subset):
    return rr.keys_of(PKT/subset/'keys.txt')


def usd(price, u=None):
    u = u or usage()
    return round(u['prompt_cache_hit_tokens'] * price['hit'] + u['prompt_cache_miss_tokens'] * price['miss'] + u['completion_tokens'] * price['out'], 3)


def done_steps(graded):
    return {(sub, step) for sub, by in graded.items() for step, ss in by.items() if any(s['gate_pass'] for s in ss)}


if __name__ == '__main__':
    main()
