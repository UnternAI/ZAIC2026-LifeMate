import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.data import allowed_tools, import_tool_env, load_catalog, load_split
from lifemate.iface_perturb import PerturbedEnv, Perturber, selfcheck
from lifemate.prompt import installed_apps_block, tool_specs

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--ids", type=Path, default=Path(__file__).resolve().parents[2] / "configs" / "holdout_0.txt")
a = ap.parse_args()
cat_json = json.load(open(a.root / "train" / "train_tools_catalog.json", encoding="utf-8"))
ToolEnv = import_tool_env(a.root, "train")
catalog = load_catalog(a.root, "train")
ids = set(a.ids.read_text(encoding="utf-8").split())
items = [x for x in load_split(a.root, "train") if x["id"] in ids]
out = {}
for mode in ("syn", "sym", "synargs"):
    info = selfcheck(cat_json, mode)
    p = Perturber(cat_json, mode)
    pcat = p.catalog(catalog)
    orig_tools = [t for t in p.tool]
    pat = re.compile(r"(?<![\w.])(" + "|".join(re.escape(t) for t in orig_tools) + r")(?![\w])")
    bad_hash, leaks, stats, missing = [], [], {}, 0
    for x in items:
        e0 = ToolEnv("train", x["id"], root=a.root)
        for c in x["label"]["tool_calls"]:
            e0.call(c["name"], c.get("arguments") or {})
        e1 = PerturbedEnv(ToolEnv("train", x["id"], root=a.root), p, stats)
        for c in x["label"]["tool_calls"]:
            n, args = p.call_fwd(c["name"], c.get("arguments") or {})
            e1.call(n, args)
        if e0.get_state_hash() != e1.get_state_hash() or e0.get_tool_calls() != e1.get_tool_calls():
            bad_hash.append(x["id"])
        px = p.item(x)
        allowed = allowed_tools(px)
        missing += sum(t not in pcat for t in allowed)
        seen = json.dumps([tool_specs(pcat, allowed), installed_apps_block(pcat, allowed),
                           [{k: v for k, v in h.items() if k != "tool_results"} for h in px.get("history", [])],
                           px["context"]["installed_apps"]], ensure_ascii=False)
        found = set(pat.findall(seen))
        if found:
            leaks.append((x["id"], sorted(found)[:3]))

    st = {}
    e = PerturbedEnv(ToolEnv("train", items[0]["id"], root=a.root), p, st)
    r = e.validate(orig_tools[0], {})
    out[mode] = {**info, "mau": len(items), "hash_lech": bad_hash[:5], "n_hash_lech": len(bad_hash),
                 "tool_thieu_trong_catalog": missing, "n_lo_ten_goc": len(leaks), "lo_vi_du": leaks[:3],
                 "goi_ten_goc": [r, st]}
print(json.dumps(out, ensure_ascii=False, indent=1))
