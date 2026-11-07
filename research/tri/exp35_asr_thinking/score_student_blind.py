import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.toolcall import parse_output

ap = argparse.ArgumentParser()
ap.add_argument("--prompts", required=True)
ap.add_argument("--raw", required=True)
ap.add_argument("--out", required=True)

a = ap.parse_args()
items = {o["key"]: o for o in map(json.loads, filter(str.strip, open(a.prompts, encoding="utf-8")))}
raw = {o["key"]: o for o in map(json.loads, filter(str.strip, open(a.raw, encoding="utf-8")))}
base = {o["key"]: o for o in map(json.loads, filter(str.strip, open(a.base, encoding="utf-8")))} if a.base else {}
same = lambda x, y: x.strip().lower() == y.strip().lower() if isinstance(x, str) and isinstance(y, str) else x == y


def judge(it, text):
    calls, content = parse_output(text, it["catalog"])
    g = it["gold"]
    if "name" not in g:
        return not calls, not calls, calls, content
    ga = g.get("arguments") or {}
    strict = len(calls) == 1 and calls[0][0] == g["name"] and calls[0][1] == ga
    relaxed = len(calls) == 1 and calls[0][0] == g["name"] and isinstance(calls[0][1], dict) \
        and all(kk in calls[0][1] and same(calls[0][1][kk], v) for kk, v in ga.items())
    return strict, relaxed, calls, content


def split(out):
    if "</think>" in out:
        t, rest = out.split("</think>", 1)
        return t.strip(), rest
    return "", out


out = Path(a.out)
for p in ("text", "asr"):
    (out / p).mkdir(parents=True, exist_ok=True)

correct = collections.defaultdict(list)
stat = collections.defaultdict(collections.Counter)

for f in fresp.values():
    f.close()

tot = collections.Counter()
for s in stat.values():
    tot.update(s)
summary = {"lop": {c: dict(s) for c, s in sorted(stat.items())}, "tong": dict(tot)}
(out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=1))
