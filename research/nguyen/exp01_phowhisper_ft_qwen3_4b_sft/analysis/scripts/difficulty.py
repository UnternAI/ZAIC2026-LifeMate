import os, sys, json, re, collections as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, samples, tools_by_name
R = samples("train"); T = tools_by_name("train")

tiers = C.Counter(); cs = C.Counter(); L = []
for r in R:
    G = r["label"]["tool_calls"]; k = [T[c["name"]]["kind"] for c in G]
    xref = any(T[c["name"]]["parameters"]["properties"].get(a, {}).get("x-ref") for c in G for a in c["arguments"])
    if not G: t = "T0 empty []"
    elif G[-1]["name"] == "sys.ask_missing_info" and len(G) == 1: t = "T1a ask only"
    elif len(G) == 1 and not xref: t = "T1b single call, no id needed"
    elif len(G) == 1: t = "T1c single call with id (id from history)"
    elif len(G) == 2: t = "T2 two calls (mostly lookup->write / write+ask)"
    else: t = "T3 >=3 calls"
    tiers[t] += 1
    if cond.search(r["audio_text"]):
        has_w = "write" in k
        cs["conditional -> has write (condition true / unconditional part)" if has_w else ("conditional -> reads only (condition false)" if G else "conditional -> [] (decided from history)")] += 1
L.append("Difficulty tiers (gold structure): " + json.dumps(dict(sorted(tiers.items())), ensure_ascii=False))
L.append("Conditional requests outcome: " + json.dumps(dict(cs), ensure_ascii=False))
w = C.Counter(c["name"] for r in R for c in r["label"]["tool_calls"] if T[c["name"]]["kind"] == "write")
L.append(f"distinct write tools used: {len(w)}; writes total {sum(w.values())}")
dups = sum(1 for r in R if len({json.dumps(c, sort_keys=True) for c in r['label']['tool_calls']}) < len(r['label']['tool_calls']))
L.append(f"samples with an exactly repeated gold call: {dups}")
same_tool_twice = sum(1 for r in R if len({c['name'] for c in r['label']['tool_calls']}) < len(r['label']['tool_calls']))
open(OUT / "out" / "difficulty.txt", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
