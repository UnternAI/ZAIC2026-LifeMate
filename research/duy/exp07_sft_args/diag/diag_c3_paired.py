import json, sys, statistics as st
from collections import Counter, defaultdict
O = sys.argv[1] + "/duy_exp05_train_ab_"
ON, OFF, ZS, F0 = sys.argv[2:6]
def load(tag):
    rows = {r["id"]: r for r in map(json.loads, open(O + tag + "_rows.jsonl"))}
    msgs = {}
    for t in map(json.loads, open(O + tag + "_traj.jsonl")):
        ms = t["messages"]; k = max(i for i, m in enumerate(ms) if m["role"] == "user") + 1
        msgs[t["id"]] = [json.dumps({kk: m.get(kk) for kk in ("content", "tool_calls")}, sort_keys=True, ensure_ascii=False)
                         .replace('"id": "', '"_') for m in ms[k:] if m["role"] == "assistant"]
    return rows, msgs
ron, mon = load(ON); roff, moff = load(OFF); rzs = {r["id"]: r for r in map(json.loads, open(O + ZS + "_rows.jsonl"))}
rf0 = {r["id"]: r for r in map(json.loads, open(O + F0 + "_rows.jsonl"))}
import re
strip = lambda s: re.sub(r'"_[^"]*"', '""', s)
think = []
for i in ron:
    a, b = [strip(x) for x in mon[i]], [strip(x) for x in moff[i]]
    la, lb = ron[i]["gs"]["ledger"]["calls"], roff[i]["gs"]["ledger"]["calls"]
    if len(la) != len(a) or len(lb) != len(b):
        continue
    for k in range(min(len(a), len(b))):
        if a[k] != b[k]:
            break
        think.append((i, k, la[k]["completion_tokens"] - lb[k]["completion_tokens"]))
t0 = {i: d for i, k, d in think if k == 0}
print("turn-0 identical on/off:", len(t0), "of", len(ron), "| all identical turns:", len(think))
d0 = sorted(t0.values()); print("turn-0 on-off token diff p5/p50/p95:", d0[len(d0)//20], st.median(d0), d0[19*len(d0)//20])
print("diff histogram (turn 0):", dict(sorted(Counter(min(x, 50) // 5 * 5 if x >= 5 else x for x in d0).items())))
EMPTY = 3
def share(ids):
    ids = [i for i in ids if i in t0]
    return f"{sum(t0[i] <= EMPTY for i in ids)}/{len(ids)} empty (<= {EMPTY}), median think {st.median([t0[i] for i in ids]) if ids else None}"
hard = [i for i in ron if rzs[i]["score"] < 1]; easy = [i for i in ron if rzs[i]["score"] >= 1]
print("zero-shot thinking-on failed (hard):", share(hard)); print("zero-shot solved (easy):", share(easy))
for b in ("act", "ask", "empty"):
    print("gold", b, share([i for i in ron if ron[i]["behaviour"] == b]))
isask = lambda r: any(c["name"] == "sys.ask_missing_info" for c in r["pred"])
flip = [i for i in ron if ron[i]["behaviour"] == "act" and isask(ron[i]) and not isask(rf0[i])]
print("act->ask in TH-mix t512 where F0 acted:", len(flip), "| turn-0 measurable:", share(flip))
print("  of these, also ask in TH-mix think-off:", sum(isask(roff[i]) for i in flip))
