import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.data import load_catalog, load_split

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--asr-rows", required=True)
ap.add_argument("--reuse", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

items = {x["id"]: x for x in load_split(a.root, "train")}
cat = {n: {"parameters": t.get("parameters") or {}} for n, t in load_catalog(a.root, "train").items()}
prom, cnt = {}, collections.Counter()
for l in open(a.asr_rows, encoding="utf-8"):
    o = json.loads(l)
    i = cnt[o["id"]]
    cnt[o["id"]] += 1
    prom[f"{o['id']}_{i:02d}"] = o["segments"][0][0]


n = 0

print(f"{n} prompt -> {a.out}")
