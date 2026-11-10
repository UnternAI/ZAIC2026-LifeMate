import argparse, collections, difflib, json, re, sys, unicodedata

ap = argparse.ArgumentParser()
ap.add_argument("--detail", required=True)
ap.add_argument("--train", required=True)
ap.add_argument("--textnorm-dir", required=True)
a = ap.parse_args()
sys.path.insert(0, a.textnorm_dir)
import textnorm_frozen as tn

d = json.load(open(a.detail, encoding="utf-8"))
gold = {}
for line in open(a.train, encoding="utf-8"):
    x = json.loads(line)
    gold[x["audio"]] = x["audio_text"]
    for h in x.get("history", []):
        if h["role"] == "user":
            gold[h["audio"]] = h["audio_text"]


def tonekey(t):
    n = unicodedata.normalize("NFD", t)
    return base(t), "".join(sorted(c for c in n if unicodedata.category(c) == "Mn"))


def harmless(gs, hs):
    if gs and len(gs) == len(hs) and all(tonekey(x) == tonekey(y) or any(x in G and y in G for G in GROUPS) for x, y in zip(gs, hs)):
        return True
    return (not gs and all(w in FILL for w in hs)) or (not hs and all(w in FILL for w in gs))


cat, sub, pair_stat = collections.Counter(), collections.Counter(), collections.defaultdict(collections.Counter)
ntok = 0


tot = sum(cat.values())

for c, n in cat.most_common():
    print(f"  {c:30s} {n:5d}  {100 * n / tot:4.1f}%  WER {100 * n / ntok:.2f}%")


for p, c in sorted(pair_stat.items(), key=lambda t: -sum(t[1].values())):
    print(f"  {p[0]} -> {p[1]}: {dict(c)}")
