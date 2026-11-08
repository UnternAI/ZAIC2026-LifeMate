import argparse
import collections
import json

ap = argparse.ArgumentParser()
ap.add_argument("--v5b-asr", required=True)
ap.add_argument("--block", required=True)
ap.add_argument("--verdict", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
asr = {key(r): r for r in map(json.loads, open(a.v5b_asr, encoding="utf-8"))}
keep = {v["key"].split(":", 1)[1] for v in map(json.loads, open(a.verdict, encoding="utf-8")) if v["keep"]}
st = collections.Counter()

with open(a.out, "w", encoding="utf-8") as f:
    for k in sorted(asr):
        f.write(json.dumps(asr[k], ensure_ascii=False) + "\n")
