import argparse
import collections
import json
import re

ap = argparse.ArgumentParser()
ap.add_argument("--sel", required=True)
ap.add_argument("--packet", required=True)
ap.add_argument("--text-rows", required=True)
ap.add_argument("--asr-rows", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()


def steps(path):
    out, cnt = {}, collections.Counter()
    for l in open(path, encoding="utf-8"):
        o = json.loads(l)
        i = cnt[o["id"]]
        cnt[o["id"]] += 1
        seg = o["segments"]
        out[f"{o['id']}_{i:02d}"] = (seg[0][0], seg[-1][0])
    return out


rows = {"text": steps(a.text_rows), "asr": steps(a.asr_rows)}
ref, tools = {}, {}

FN = re.compile(r"<function=([^>\s]+)>")
out, bad = [], collections.Counter()

with open(a.out, "w", encoding="utf-8") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
