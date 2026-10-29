import json, random, statistics, collections, sys

R = {c: {r["id"]: r for r in map(json.loads, open(OUT.format(c)))} for c in CORES}
ids = sorted(R["tau2"])
assert all(sorted(R[c]) == ids for c in CORES), "id sets differ"
n = len(ids)
def pct(xs, q):
    xs = sorted(xs); k = (len(xs) - 1) * q; f = int(k); c = min(f + 1, len(xs) - 1)
    return xs[f] + (xs[c] - xs[f]) * (k - f)
bad = lambda r: r["termination"] in ("timeout", "agent_error")
clean = [i for i in ids if not any(bad(R[c][i]) for c in CORES)]
print(f"n={n}  clean (no core timed out / agent_error) = {len(clean)}")
print(f"{'core':14} {'score':>6} {'perf':>4} {'clean':>6} {'ownclean':>8} {'t/o+err':>7} {'t/o sc':>6} {'trunc_rows':>10} {'trunc_sc':>8} p50/server")
for c in CORES:
    rs = R[c]
    sc = 100 * statistics.mean(rs[i]["score"] for i in ids)
    perf = sum(rs[i]["score"] >= 1 for i in ids)
    cl = 100 * statistics.mean(rs[i]["score"] for i in clean)
    own = [i for i in ids if not bad(rs[i])]
    oc = 100 * statistics.mean(rs[i]["score"] for i in own)
    to = [i for i in ids if bad(rs[i])]
    tos = 100 * statistics.mean(rs[i]["score"] for i in to) if to else float("nan")
    tr = [i for i in ids if rs[i].get("truncated", 0)]
    trs = 100 * statistics.mean(rs[i]["score"] for i in tr) if tr else float("nan")
    bys = collections.defaultdict(list)
    for i in ids: bys[rs[i]["server"][-7:-3]].append(rs[i]["seconds"])
    srv = " ".join(f"{s}:{pct(v,.5):.0f}s/to{sum(bad(rs[i]) for i in ids if rs[i]['server'][-7:-3]==s)}" for s, v in sorted(bys.items()))
    print(f"{c:14} {sc:6.2f} {perf:4d} {cl:6.2f} {oc:8.2f} {len(to):7d} {tos:6.1f} {len(tr):10d} {trs:8.1f} {srv}")

print("\nclean subset by behaviour / app")
for c in CORES:
    rs = R[c]; out = []
    for b in ("act", "ask", "empty"):
        s = [rs[i]["score"] for i in clean if rs[i]["behaviour"] == b]
        out.append(f"{b} {100*statistics.mean(s):.2f} (n={len(s)})")
    for u in (False, True):
        s = [rs[i]["score"] for i in clean if rs[i]["unseen_app"] == u]
        out.append(f"{'unseen' if u else 'seen'} {100*statistics.mean(s):.2f} (n={len(s)})")
    print(f"{c:14}", " | ".join(out))

random.seed(0)
def boot(a, b, ix, B=10000):
    d = [a[i]["score"] - b[i]["score"] for i in ix]
    m = statistics.mean(d)
    bs = sorted(statistics.mean(random.choices(d, k=len(d))) for _ in range(B))
    w = sum(x > 0 for x in d); l = sum(x < 0 for x in d)
    return 100 * m, 100 * bs[int(.025 * B)], 100 * bs[int(.975 * B)], w, l
print("\npaired diff vs tau2 (bootstrap 95% CI, 10k): all n=160 | clean")
for c in CORES[1:]:
    a = boot(R[c], R["tau2"], ids); b = boot(R[c], R["tau2"], clean)
    print(f"{c:14} all {a[0]:+6.2f} [{a[1]:+6.2f},{a[2]:+6.2f}] W/L {a[3]}/{a[4]} | clean {b[0]:+6.2f} [{b[1]:+6.2f},{b[2]:+6.2f}] W/L {b[3]}/{b[4]}")
print("\npaired diff openai_agents vs others (all)")

key = lambda r: json.dumps(r["pred"], sort_keys=True, ensure_ascii=False)
k1 = lambda r: json.dumps(r["pred"][:1], sort_keys=True, ensure_ascii=False)
print("\nidentical full pred list (upper) / identical first call (lower), all 160")
print(" " * 14 + "".join(f"{c[:10]:>11}" for c in CORES))
for a in CORES:
    row = []
    for b in CORES:
        if a == b: row.append("-"); continue
        f = key if CORES.index(b) > CORES.index(a) else k1
        row.append(f"{sum(f(R[a][i]) == f(R[b][i]) for i in ids)}")
    print(f"{a:14}" + "".join(f"{x:>11}" for x in row))

print("\nper-id score: #ids where all 5 cores agree:", sum(len({R[c][i]['score'] for c in CORES}) == 1 for i in ids))
mean5 = 100 * statistics.mean(statistics.mean(R[c][i]["score"] for c in CORES) for i in ids)
orac = 100 * statistics.mean(max(R[c][i]["score"] for c in CORES) for i in ids)
print(f"mean of 5 cores {mean5:.2f}; per-id max over cores (oracle) {orac:.2f}")

print("\nscore by termination")
for c in CORES:
    d = collections.defaultdict(list)
    for i in ids: d[R[c][i]["termination"]].append(R[c][i]["score"])
    print(f"{c:14}", ", ".join(f"{k} {len(v)}:{100*statistics.mean(v):.1f}" for k, v in sorted(d.items())))
print("\nlatency p50/p90/p99, mean completion tokens, mean prompt_tokens_max")
for c in CORES:
    s = [R[c][i]["seconds"] for i in ids]; ct = [R[c][i]["completion_tokens"] for i in ids]
    print(f"{c:14} {pct(s,.5):6.1f} {pct(s,.9):6.1f} {pct(s,.99):6.1f}  ct_mean {statistics.mean(ct):6.0f}  ptmax_mean {statistics.mean(R[c][i]['prompt_tokens_max'] for i in ids):6.0f}")
