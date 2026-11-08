import json, sys
from pathlib import Path
from collections import Counter
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import build_sft as B
O = sys.argv[1]
ids = set(open(B.HERE / "T_app.txt").read().split())
gold = {}
for t in map(json.loads, open(f"{O}/duy_exp05_train_exp07_gold_tapp_traj.jsonl")):
    if t["id"] in ids:
        gold[t["id"]] = B.split_asks(t["messages"])[0]
th = {}
for r in map(json.loads, open(f"{O}/duy_exp07_think_sft_all.jsonl")):
    if r["id"] in gold:
        th[r["id"]] = B.close_like_gold(r["messages"])[0]
def turns(msgs):
    out = []
    for m in msgs[B.current_start(msgs):]:
        if m["role"] != "assistant":
            continue
        calls = [(c["function"]["name"], json.dumps(json.loads(c["function"]["arguments"]) if isinstance(c["function"]["arguments"], str) else c["function"]["arguments"], sort_keys=True, ensure_ascii=False)) for c in m.get("tool_calls") or []]
        out.append(("call", tuple(sorted(calls))) if calls else ("text", (m.get("content") or "").strip()))
    return out
c = Counter()
for i, t in th.items():
    a, g = turns(t), turns(gold[i])
    c["ids"] += 1
    if a == g: c["identical"] += 1; continue
    names = lambda ts: [tuple(sorted(x[0] for x in v)) if k == "call" else ("TEXT",) for k, v in ts]
    flat = lambda ts: sorted(x[0] for k, v in ts if k == "call" for x in v)
    if len(a) != len(g): c["n_turns_differ"] += 1
    if names(a) == names(g): c["same_rounds_names_args_differ"] += 1
    elif flat(a) == flat(g): c["same_calls_names_other_grouping"] += 1
    else: c["call_names_differ"] += 1
    if any(k == "call" and len(v) > 1 and any(x[0] == B.ASK for x in v) for k, v in a): c["bundled_ask"] += 1
    if a[-1][0] == "text" and g[-1][0] == "text" and a[-1] != g[-1]: c["closing_or_empty_text_differs"] += 1
    if [x for x in a if x[0] == "call"] == [x for x in g if x[0] == "call"]: c["calls_identical_text_turns_differ"] += 1
print(dict(c))
