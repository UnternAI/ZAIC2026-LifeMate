import json, copy, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, OUT, samples, initial_state, zaic

zt = zaic("train")
rows = samples("train")
bad_hash, bad_res, rejected, bad_apps, n = [], [], [], [], 0
out = open(OUT / "out" / "gold_submission.jsonl", "w", encoding="utf-8")
for r in rows:
    sid = r["id"]; lab = r["label"]
    env = zt.ToolEnv("train", sid, root=DATA)
    before = copy.deepcopy(env.states)
    res = [env.call(c["name"], c.get("arguments") or {}) for c in lab["tool_calls"]]
    h = env.get_state_hash()
    init = {k: v for k, v in initial_state("train", sid).items() if k != "_meta"}
    gold_state = {**init, **lab["final_state"]}
    gh = zt.state_hash(gold_state)
    if h != gh:
        bad_hash.append(sid)
    if res != lab["tool_results"]:
        bad_res.append(sid)
    if any(not x.get("ok", True) for x in res):
        rejected.append(sid)
    changed = {a for a, st in env.states.items() if st != before.get(a)}
    if changed != set(lab["final_state"]):
        bad_apps.append((sid, sorted(changed), sorted(lab["final_state"])))
    out.write(json.dumps({"id": sid, "tool_calls": env.get_tool_calls(), "state_hash": h}, ensure_ascii=False) + "\n")
    n += 1
out.close()
print(f"replayed {n}; hash mismatch {len(bad_hash)} {bad_hash[:10]}")
print(f"tool_results mismatch {len(bad_res)} {bad_res[:10]}")
print(f"samples with a rejected gold call {len(rejected)} {rejected[:10]}")
print(f"changed-app set != final_state keys {len(bad_apps)} {bad_apps[:10]}")
