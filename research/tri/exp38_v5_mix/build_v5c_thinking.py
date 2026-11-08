import argparse
import collections
import json

ap = argparse.ArgumentParser()
ap.add_argument("--exp09", required=True)
ap.add_argument("--v5b-asr", required=True)
ap.add_argument("--new", nargs="+", required=True)
ap.add_argument("--reuse-keys", required=True)

ap.add_argument("--out-text", required=True)
ap.add_argument("--out-asr", required=True)

a = ap.parse_args()

text, asr = {}, {}
for l in open(a.exp09, encoding="utf-8"):
    r = json.loads(l)
    text[key(r)] = row(r, "exp09")
for l in open(a.v5b_asr, encoding="utf-8"):
    r = json.loads(l)
    asr[key(r)] = row(r, r["think_style"])
n_new = collections.Counter()

new_text = {k for k, v in text.items() if v["think_style"] != "exp09"}
reuse = {key(json.loads(l)) for l in open(a.reuse_keys, encoding="utf-8")}
cand = sorted((reuse & new_text) - set(asr))
if a.out_reuse_cand:
    with open(a.out_reuse_cand, "w", encoding="utf-8") as f:
        for k in cand:
            f.write(json.dumps({**text[k], "think_style": "reuse_" + text[k]["think_style"]}, ensure_ascii=False) + "\n")
n_reuse = 0
if a.reuse_pass:
    for l in open(a.reuse_pass, encoding="utf-8"):
        r = json.loads(l)
        if key(r) in set(cand):
            asr[key(r)] = row(r, r["think_style"])
            n_reuse += 1
for path, d in ((a.out_text, text), (a.out_asr, asr)):
    with open(path, "w", encoding="utf-8") as f:
        for k in sorted(d):
            f.write(json.dumps(d[k], ensure_ascii=False) + "\n")
