import os, sys, json, re, collections as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import samples, tools_by_name


def flat_strings(x, acc):
    if isinstance(x, dict):
        for v in x.values(): flat_strings(v, acc)
    elif isinstance(x, list):
        for v in x: flat_strings(v, acc)
    elif isinstance(x, (str, int, float)) and not isinstance(x, bool):
        acc.add(str(x))
    return acc

R = samples("train"); T = tools_by_name("train")
tab = C.Counter(); prefix = C.defaultdict(C.Counter); wcount = C.Counter()
for r in R:
    calls = r["label"]["tool_calls"]; res = r["label"]["tool_results"]
    hv = set()
    for h in r["history"]:
        flat_strings(h.get("tool_results"), hv); flat_strings(h.get("tool_calls"), hv)
    for i, c in enumerate(calls):
        t = T[c["name"]]; props = t["parameters"]["properties"]
        for k, v in c["arguments"].items():
            if not props.get(k, {}).get("x-ref"): continue
            prev = set()
            for j in range(i): flat_strings(res[j], prev)
            tab[("in_history" if str(v) in hv else "not_in_history", "re-read_this_turn" if str(v) in prev else "no_read")] += 1
        if t["kind"] == "write":
            a = c["name"].split(".")[0]
            same = tuple(sorted({p["name"] for p in calls[:i] if p["name"].startswith(a + ".") and T[p["name"]]["kind"] == "read"}))
            prefix[c["name"]][(same, "hist" if r["history"] else "nohist")] += 1; wcount[c["name"]] += 1
import io, contextlib
print("x-ref values (history availability x re-read):")
for k, v in sorted(tab.items()): print("  ", k, v)
print("\nWrite tool -> same-app reads before it (top 30 write tools):")
for n, cnt in wcount.most_common(30):
    print(f"{n} ({cnt}): " + "; ".join(f"{list(k[0]) or '-'}[{k[1]}]x{v}" for k, v in prefix[n].most_common(4)))
