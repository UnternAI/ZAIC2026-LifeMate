import os, sys, json, collections as C, statistics as st
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, samples, tools_by_name, zaic
zt = zaic("train"); tok = zt.utils._tokens; T = tools_by_name("train"); R = samples("train")
def f1(a, b):
    i = len(a & b)
    return 0 if not i else 2 * i / (len(a) + len(b))
rows = C.defaultdict(list); ex = C.defaultdict(list); nsamp = 0
for r in R:
    has = False
    src = tok(r["audio_text"])
    src = src | set().union(*[tok(h.get("text", "")) | tok(h.get("audio_text", "")) | tok(json.dumps(h.get("tool_results", []), ensure_ascii=False)) for h in r["history"]] or [set()])
    src |= tok(json.dumps([res for c0, res in zip(r["label"]["tool_calls"], r["label"]["tool_results"]) if T[c0["name"]]["kind"] == "read"], ensure_ascii=False)) | tok(json.dumps(r["context"]["user_profile"], ensure_ascii=False))
    for c in r["label"]["tool_calls"]:
        pr = T[c["name"]]["parameters"]["properties"]
        for k, v in c["arguments"].items():
            if pr.get(k, {}).get("x-match") != "fuzzy" or not isinstance(v, str): continue
            has = True
            g = tok(v); u = tok(r["audio_text"])
            cov_utt = len(g & u) / max(1, len(g)); cov_all = len(g & src) / max(1, len(g))
            rows[f"{c['name']}.{k}"].append((f1(g, u), cov_utt, cov_all, len(g)))
            if len(ex[f"{c['name']}.{k}"]) < 2: ex[f"{c['name']}.{k}"].append((r["audio_text"][:80], v[:80]))
    nsamp += has
L = [f"samples with >=1 fuzzy argument in gold: {nsamp}/{len(R)}",
     f"{'param':40s} {'n':>4s} {'F1(utt)':>8s} {'gold-tok in utt':>15s} {'gold-tok in any input':>21s} {'#tok':>5s}"]
allr = [x for v in rows.values() for x in v]
for k, v in sorted(rows.items(), key=lambda x: -len(x[1]))[:30]:
    L.append(f"{k:40s} {len(v):4d} {st.mean(x[0] for x in v):8.2f} {st.mean(x[1] for x in v):15.2f} {st.mean(x[2] for x in v):21.2f} {st.mean(x[3] for x in v):5.1f}  e.g. {ex[k][0]}")
L.append(f"ALL fuzzy values: n={len(allr)}; mean F1 vs utterance {st.mean(x[0] for x in allr):.2f}; share of gold tokens found in some input {st.mean(x[2] for x in allr):.2f}")
for thr in (0.3, 0.5, 0.7):
    L.append(f"  fraction of fuzzy values whose F1 with the raw utterance >= {thr}: {sum(x[0] >= thr for x in allr)/len(allr):.2f}")
open(OUT / "out" / "fuzzy_stats.txt", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
