import argparse
import collections
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--tag", action="append", required=True)
ap.add_argument("--budget", type=int, default=1024)
a = ap.parse_args()
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(a.tokenizer)
CFGS = [(n, k, w) for n in (6, 8, 12) for k in (3, 4) for w in (256, 512)]


def detect(ids, n, k, w):
    cnt, q = collections.Counter(), collections.deque()
    for i in range(n - 1, len(ids)):
        g = tuple(ids[i - n + 1:i + 1])
        cnt[g] += 1
        q.append((i, g))
        while q and q[0][0] <= i - w:
            _, old = q.popleft()
            cnt[old] -= 1
        if cnt[g] >= k:
            return i + 1
    return None
