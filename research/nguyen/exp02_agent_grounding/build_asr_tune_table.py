import json, sys


import jiwer
from textnorm import norm


gold = {}


rows = {}


def wer(keys, k):
    return 100 * jiwer.wer([norm(rows[a]["gold"]) or "x" for a in keys], [norm(rows[a].get(k) or "") for a in keys])


allk = list(rows)
