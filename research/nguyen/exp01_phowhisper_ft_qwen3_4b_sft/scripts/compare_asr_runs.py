import json, re, collections, sys
sys.path.insert(0, "asr")
from textnorm import norm
q = {r["utt"]: r["hyp"] for r in map(json.loads, open("out/asr/public_qwen3asr06.jsonl", encoding="utf-8"))}
p = {r["utt"]: r["hyp"] for r in map(json.loads, open("out/asr/public_ft1.jsonl", encoding="utf-8"))}
def sub(d): return {r["id"]: r for r in map(json.loads, open(d + "/submission.jsonl", encoding="utf-8"))}
A, B = sub("out/agent/final_public"), sub("out/agent/qasr_public")
cjk = sum(bool(re.search(r"[぀-ヿ一-鿿]", t)) for t in q.values())
print("utts with CJK chars:", cjk)

import jiwer
ref = [norm(p[u]) or "x" for u in p]; hyp = [norm(q[u]) or "x" for u in p]
print("Qwen vs PhoWhisper-ft WER on public:", round(100 * jiwer.wer(ref, hyp), 1))
fin = [u for u in p if u.endswith(":final")]
print("  final turns only:", round(100 * jiwer.wer([norm(p[u]) or "x" for u in fin], [norm(q[u]) or "x" for u in fin]), 1))
digits = lambda t: re.findall(r"\d", t)
print("utts with digits  qwen:", sum(bool(digits(t)) for t in q.values()), " pho:", sum(bool(digits(t)) for t in p.values()))

tr = {r["id"]: r for r in map(json.loads, open("out/agent/qasr_public/traces.jsonl", encoding="utf-8"))}
trA = {r["id"]: r for r in map(json.loads, open("out/agent/final_public/traces.jsonl", encoding="utf-8"))}
c = collections.Counter()
for i in A:
    a, b = A[i]["tool_calls"], B[i]["tool_calls"]
    na = [x["name"] for x in a]; nb = [x["name"] for x in b]
    if a == b: c["identical calls"] += 1
    elif na == nb: c["same tools, different args"] += 1
    elif a and not b: c["pho acts, qwen empty"] += 1
    elif nb and nb[-1] == "sys.ask_missing_info" and not (na and na[-1] == "sys.ask_missing_info"): c["qwen asks, pho did not"] += 1
    else: c["different tools"] += 1
for k, v in c.most_common(): print(f"{k:30s} {v}")
print("stop reasons pho:", collections.Counter(t.get("stop") for t in trA.values()))
print("stop reasons qwen:", collections.Counter(t.get("stop") for t in tr.values()))

kinds = collections.Counter()
for i in A:
    a, b = A[i]["tool_calls"], B[i]["tool_calls"]
    if [x["name"] for x in a] == [x["name"] for x in b] and a != b:
        for x, y in zip(a, b):
            for k in set(x.get("arguments", {})) | set(y.get("arguments", {})):
                if x.get("arguments", {}).get(k) != y.get("arguments", {}).get(k): kinds[k] += 1
print("differing arg keys:", kinds.most_common(12))
