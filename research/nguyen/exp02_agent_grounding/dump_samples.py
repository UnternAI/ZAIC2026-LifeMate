import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "src"), str(HERE.parents[1])]
from compare_runs import behaviour, per_sample_scores
from lifemate.data import import_tool_env, load_catalog, load_jsonl, load_split, user_audio_paths

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True); ap.add_argument("--split", required=True); ap.add_argument("--tag", required=True)
ap.add_argument("--ids", type=Path); ap.add_argument("--asr", type=Path, required=True)
a = ap.parse_args()
out_dir = HERE / "out"


trace = {r["id"]: r for r in load_jsonl(trace_path)} if trace_path.exists() else {}
asr = {r["audio"]: r["text"] for r in load_jsonl(a.asr)}
items = {x["id"]: x for x in load_split(a.root, a.split)}
ids = a.ids.read_text().split() if a.ids else sorted(pred)
labelled = a.split == "train"

scores, gold_hash = {}, {}
if labelled:
    ToolEnv = import_tool_env(a.root, "train")
    catalog = load_catalog(a.root, "train")
    for i in ids:
        env = ToolEnv("train", i, root=a.root)
        for c in items[i]["label"]["tool_calls"]:
            env.call(c["name"], c.get("arguments") or {})
        gold_hash[i] = env.get_state_hash()
    scores = per_sample_scores(a.root, pred, ids, items, gold_hash, catalog)


n_written = 0


print(msg)
