import csv, json, sys, collections

run, per_sample, tax_path = sys.argv[1], sys.argv[2], sys.argv[3]
show = sys.argv[sys.argv.index("--show") + 1] if "--show" in sys.argv else None
show_n = int(sys.argv[sys.argv.index("--show") + 2]) if show else 0

score = {r["id"]: r for r in csv.DictReader(open(per_sample, encoding="utf-8"))}
tags = {r["id"]: (r["tags"].split("|") if r["tags"] else []) + [f"calls={min(int(r['n_calls']), 4)}{'+' if int(r['n_calls']) >= 4 else ''}"]
        for r in csv.DictReader(open(tax_path, encoding="utf-8"))}
traces = {t["id"]: t for t in map(json.loads, open(f"{run}/traces.jsonl", encoding="utf-8"))}
sub = {s["id"]: s for s in map(json.loads, open(f"{run}/submission.jsonl", encoding="utf-8"))}
ids = [i for i in sub if i in score]
sc = lambda i: 100 * float(score[i]["score"])
print(f"samples {len(ids)}  mean score {sum(map(sc, ids)) / len(ids):.2f}  hash_ok {sum(score[i]['hash_ok'] in ('1', 'True', 'true') for i in ids) / len(ids) * 100:.1f}%")

by = collections.defaultdict(list)
for i in ids:
    for t in tags.get(i, []):
        by[t].append(sc(i))
print(f"\n{'tag':42s} {'n':>5s} {'score':>7s}")
for t, v in sorted(by.items(), key=lambda kv: -len(kv[1])):
    print(f"{t:42s} {len(v):5d} {sum(v) / len(v):7.2f}")

stops = collections.Counter(traces[i].get("stop") or ("error" if "error" in traces[i] else "?") for i in ids)
guard = collections.Counter(g["msg"].split(":")[0] for i in ids for g in traces[i].get("guard", []))
print("\nstop reasons:", dict(stops))
print("guardrail hits:", dict(guard))
diff = collections.Counter()
for i in ids:
    g = int(score[i].get("n_gold", 0) or 0); p = len(sub[i]["tool_calls"])
    diff["fewer" if p < g else "more" if p > g else "same"] += 1
print("predicted vs gold call count:", dict(diff))
el = sorted(traces[i].get("elapsed_s", 0) for i in ids)
print(f"episode seconds p50 {el[len(el) // 2]:.1f}  p95 {el[int(.95 * len(el))]:.1f}  max {el[-1]:.1f}")

if show:
    n = 0
    for i in ids:
        if show in tags.get(i, []) and sc(i) < 100:
            print(f"\n--- {i} score {sc(i):.0f}")
            print("pred:", json.dumps(sub[i]["tool_calls"], ensure_ascii=False)[:600])
            print("trace stop:", traces[i].get("stop"), "| guard:", [g["msg"][:80] for g in traces[i].get("guard", [])][:3])
            n += 1
            if n >= show_n:
                break
