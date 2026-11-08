import argparse
import collections
import json
import random
from pathlib import Path

ap = argparse.ArgumentParser()


ap.add_argument("--thinking-out", required=True)


ap.add_argument("--out")
a = ap.parse_args()

think = {}
src = collections.Counter()
for l in open(a.reuse, encoding="utf-8"):
    r = json.loads(l)
    think[key(r)] = (r, "reuse_" + r["think_style"])
for pair in a.exp:
    tf, kf = pair.split("=")
    keep = {json.loads(l)["key"] for l in open(kf, encoding="utf-8") if json.loads(l)["keep"]}
    name = Path(tf).parent.name.split("_")[1]
    for l in open(tf, encoding="utf-8"):
        r = json.loads(l)
        if key(r) in keep:
            assert key(r) not in think, key(r)
            think[key(r)] = (r, f"{name}_{r['think_style']}")
with open(a.thinking_out, "w", encoding="utf-8") as f:
    for k, (r, s) in think.items():
        src[s.split("_")[0]] += 1
        f.write(json.dumps({"sample_id": r["sample_id"], "step_index": int(r["step_index"]), "reasoning": r["reasoning"],
                            "think_style": s}, ensure_ascii=False) + "\n")

if not a.asr_rows:
    raise SystemExit(0)

clean = [json.loads(l) for l in open(a.clean, encoding="utf-8")]
cp, cnt = {}, collections.Counter()
for o in clean:
    i = cnt[o["id"]]
    cnt[o["id"]] += 1
    cp[f"{o['id']}_{i:02d}"] = o["segments"][0][0]
asr_keep, stat, cnt = [], collections.Counter(), collections.Counter()


rows = clean + asr_keep
random.Random(0).shuffle(rows)
with open(a.out, "w", encoding="utf-8") as f:
    for o in rows:
        f.write(json.dumps(o, ensure_ascii=False) + "\n")
