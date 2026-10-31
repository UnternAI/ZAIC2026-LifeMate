import json, collections


R = {c: {r["id"]: r for r in map(json.loads, open(OUT.format(c)))} for c in CORES}
cat = {c: {} for c in CORES}
for line in open(CATS):
    c, rest = line.rstrip("\n").split("\t")
    k, idl = rest.rsplit(": ", 1)
    for i in idl.split(): cat[c][i] = k
def lab(c, i): return cat[c].get(i, "perfect")
for a, b in [("tau2", "openai_agents"), ("tau2", "smolagents"), ("tau2", "qwen_agent")]:
    print(f"\n== {a} -> {b}: score changes (category {a} => {b}), first-call same?")
    tr = collections.Counter()
    for i in sorted(R[a]):
        ra, rb = R[a][i], R[b][i]
        if ra["score"] == rb["score"]: continue
        same1 = ra["pred"][:1] == rb["pred"][:1]
        tr[(lab(a, i), lab(b, i))] += 1
        print(f"{i} {ra['behaviour']:5} {ra['score']:.2f}->{rb['score']:.2f} first_same={int(same1)} {ra['termination'][:5]}/{rb['termination'][:5]} turns {ra['turns']}/{rb['turns']} | {lab(a,i)} => {lab(b,i)}")
    gain = sum(R[b][i]["score"] - R[a][i]["score"] for i in R[a] if R[a][i]["pred"][:1] != R[b][i]["pred"][:1])
    gain2 = sum(R[b][i]["score"] - R[a][i]["score"] for i in R[a] if R[a][i]["pred"][:1] == R[b][i]["pred"][:1])
    print(f"score delta from ids whose first call differs: {100*gain/160:+.2f}; first call same: {100*gain2/160:+.2f}")
