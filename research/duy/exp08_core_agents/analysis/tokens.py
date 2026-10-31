import json, statistics, collections

R = {c: {r["id"]: r for r in map(json.loads, open(OUT.format(c)))} for c in CORES}
ids = sorted(R["tau2"])
bad = lambda r: r["termination"] in ("timeout", "agent_error")
clean = [i for i in ids if not any(bad(R[c][i]) for c in CORES)]
print("clean subset: completion tokens total / per turn, turns mean, truncated rows")
for c in CORES:
    ct = [R[c][i]["completion_tokens"] for i in clean]; t = [R[c][i]["turns"] for i in clean]
    print(f"{c:14} ct {statistics.mean(ct):6.0f}  per-turn {sum(ct)/sum(t):6.0f}  turns {statistics.mean(t):.2f}  trunc {sum(1 for i in clean if R[c][i]['truncated'])}  calls {sum(len(R[c][i]['pred']) for i in clean)}")
tr = {c: {i for i in ids if R[c][i]["truncated"]} for c in CORES}
allt = set().union(*tr.values())
print("\ntruncated ids: per core status on each id (T=truncated, o=timeout, e=agent_error, .=ok) with score")
print("\nbad (timeout/agent_error) ids per core overlap")
bs = {c: {i for i in ids if bad(R[c][i])} for c in CORES}
for c in CORES: print(c, len(bs[c]), "also bad in >=2 other cores:", sum(1 for i in bs[c] if sum(i in bs[d] for d in CORES if d != c) >= 2))
print("ids bad in >=3 cores:", sorted(i for i in ids if sum(i in bs[c] for c in CORES) >= 3))

print("\nask samples: per-core score")
for i in ids:
    if R["tau2"][i]["behaviour"] != "ask": continue
    print(i, " ".join(f"{R[c][i]['score']:.2f}" for c in CORES), " | oa pred:", [p["name"] for p in R["openai_agents"][i]["pred"]], "| tau2 pred:", [p["name"] for p in R["tau2"][i]["pred"]])
