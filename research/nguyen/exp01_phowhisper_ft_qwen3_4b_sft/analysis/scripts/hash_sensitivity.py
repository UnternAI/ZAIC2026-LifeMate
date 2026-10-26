import os, sys, json, copy, collections as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, OUT, samples, tools_by_name, zaic
zt = zaic("train"); T = tools_by_name("train"); R = samples("train")
def H(sid, calls):
    env = zt.ToolEnv("train", sid, root=DATA)
    for c in calls: env.call(c["name"], c.get("arguments") or {})
    return env.get_state_hash()
res = C.Counter(); L = []

for k, v in sorted(res.items()): L.append(f"  {v:5d}  {k}")
open(OUT / "out" / "hash_sensitivity.txt", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
