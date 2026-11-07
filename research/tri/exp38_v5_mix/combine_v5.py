import argparse
import collections
import hashlib
import json
import random

ap = argparse.ArgumentParser()
ap.add_argument("--text", required=True)
ap.add_argument("--asr", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--check")
a = ap.parse_args()
clean = [json.loads(l) for l in open(a.text, encoding="utf-8")]
cp, cnt = {}, collections.Counter()
for o in clean:
    i = cnt[o["id"]]
    cnt[o["id"]] += 1
    cp[f"{o['id']}_{i:02d}"] = o["segments"][0][0]
keep, stat, cnt = [], collections.Counter(), collections.Counter()

rows = clean + keep
random.Random(0).shuffle(rows)
with open(a.out, "w", encoding="utf-8") as f:
    for o in rows:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
