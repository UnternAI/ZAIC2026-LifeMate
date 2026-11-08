import json
import sys
from collections import Counter

base_p, all_p, act_p = sys.argv[1:4]
base = json.load(open(base_p, encoding="utf-8"))
alls = json.load(open(all_p, encoding="utf-8"))
modes = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--modes=")), "done,cont,ask").split(",")


def mode_of(s):
    d, c = s["decision"], s["c"]
    if d == "stop":
        return "done"
    if c == "done" and d in ("ask", "force"):
        return "cont"
    if d in ("ask", "force"):
        return "ask"
    return None


iv = {}
for r in map(json.loads, open(act_p, encoding="utf-8")):
    iv[r["id"]] = [(mode_of(s), s.get("a_conf")) for s in r["log"] if mode_of(s)]
ids = sorted(set(base) & set(alls))
n = len(ids)
no_conf = sum(c is None for v in iv.values() for _, c in v)


def score(th):
    tot = 0.0
    for i in ids:
        v = iv.get(i, [])
        use = bool(v) and all(c is not None and c >= th.get(m, 2.0) for m, c in v)
        tot += alls[i] if use else base[i]
    return 100 * tot / n


grid = [0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 2.0]
