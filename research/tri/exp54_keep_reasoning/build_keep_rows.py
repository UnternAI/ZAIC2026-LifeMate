import argparse
import collections
import json


ap = argparse.ArgumentParser()
ap.add_argument("--inp", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--max-len", type=int, default=16384)
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.inp, encoding="utf-8")]


def track(r):
    return "block" if NOTE in r["segments"][0][0].split("<|im_end|>", 1)[0] else "text"


def step(r):
    return r["segments"][0][0].count(EMPTY)


think = {}
for r in rows:
    segs = r["segments"]
    if len(segs) == 2 and segs[1][1] == 1 and "</think>" in segs[1][0]:
        t = segs[1][0].split("</think>", 1)[0].strip()
        if t:
            k = (track(r), r["id"], step(r))
            assert k not in think, k
            think[k] = t

from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(a.tokenizer)
st = collections.Counter()

print(json.dumps(dict(st), ensure_ascii=False))
