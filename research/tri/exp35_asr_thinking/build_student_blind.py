import argparse
import collections
import json
import re

ap = argparse.ArgumentParser()
for k in ("packet", "exp14", "exp15", "keep41", "keep42", "text-rows", "asr-rows", "out"):
    ap.add_argument(f"--{k}", required=True)
a = ap.parse_args()


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def steps(path):
    out, cnt = {}, collections.Counter()
    for o in jl(path):
        i = cnt[o["id"]]
        cnt[o["id"]] += 1
        seg = o["segments"]
        out[f"{o['id']}_{i:02d}"] = (seg[0][0], seg[-1][0])
    return out


rows = {"text": steps(a.text_rows), "asr": steps(a.asr_rows)}
ref, tools = {}, {}

kept41 = {r["key"] for r in jl(a.keep41) if r["keep"]}
kept42 = {r["key"] for r in jl(a.keep42) if r["keep"]}
samples = collections.defaultdict(list)


def names(action):
    return [c.get("name") for c in action] if isinstance(action, list) else []


dropped = {r["key"] for r in jl(a.keep41) + jl(a.keep42) if not r["keep"]}


def cls(k):
    r, ss = ref[k], samples.get(k, [])
    if k in dropped and k not in kept42:
        return "verify_dropped"
    if any(s.get("match_gold") for s in ss):
        return "strict_but_gate"
    if any(s.get("match_relaxed") for s in ss):
        return "relaxed_but_gate"
    if r["kind"] != "call":
        return "non_call"
    g = r["gold"]["name"]
    if any(names(s.get("action")) == [g] for s in ss):
        return "wrong_value"
    return "wrong_tool"


FN = re.compile(r"<function=([^>\s]+)>")
out, bad = [], collections.Counter()

with open(a.out, "w", encoding="utf-8") as f:
    for o in out:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
