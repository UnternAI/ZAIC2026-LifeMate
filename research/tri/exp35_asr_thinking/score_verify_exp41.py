import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.toolcall import parse_output

ap = argparse.ArgumentParser()
ap.add_argument("--prompts", required=True)
ap.add_argument("--raw", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
items = {o["key"]: o for o in map(json.loads, filter(str.strip, open(a.prompts, encoding="utf-8")))}
RUNS = ["v4_prefix", "v4_noprefix", "base_prefix"]
same = lambda x, y: x.strip().lower() == y.strip().lower() if isinstance(x, str) and isinstance(y, str) else x == y


def judge(it, text):
    calls, _ = parse_output(text.rsplit("</think>", 1)[-1], it["catalog"])
    g = it["gold"]
    if "name" not in g:
        return not calls, not calls
    strict = len(calls) == 1 and calls[0][0] == g["name"] and calls[0][1] == g.get("arguments", {})
    ga = g.get("arguments") or {}
    relaxed = len(calls) == 1 and calls[0][0] == g["name"] and isinstance(calls[0][1], dict) \
        and all(k in calls[0][1] and same(calls[0][1][k], v) for k, v in ga.items())
    return strict, relaxed


res = {}
for run in RUNS:
    res[run] = {}
    for l in open(f"{a.raw}/raw_{run}.jsonl", encoding="utf-8"):
        r = json.loads(l)
        res[run][r["key"]] = judge(items[r["key"]], r["output"])
keys = list(items)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
keep, why = {}, collections.Counter()
for k in keys:
    it = items[k]
    p_s, p_r = res["v4_prefix"][k]
    b_s, _ = res["base_prefix"][k]
    ok_p = p_r if it["match_mode"] == "relaxed" else p_s
    keep[k] = ok_p or b_s
    why["v4" if ok_p else ("base" if b_s else "bỏ")] += 1
summary = {"n": len(keys), "giu": sum(keep.values()), "theo": dict(why)}
for grp in ("text", "asr"):
    for mode in ("strict", "relaxed"):
        ks = [k for k in keys if items[k]["input"] == grp and items[k]["match_mode"] == mode]
        if not ks:
            continue
        summary[f"{grp}/{mode}"] = {
            "n": len(ks), "giu": sum(keep[k] for k in ks),
            "v4+thinking dung chat": sum(res["v4_prefix"][k][0] for k in ks),
            "v4+thinking dung noi": sum(res["v4_prefix"][k][1] for k in ks),
            "v4 tu nghi dung chat": sum(res["v4_noprefix"][k][0] for k in ks),
            "base+thinking dung chat": sum(res["base_prefix"][k][0] for k in ks)}
with open(out / "verdict.jsonl", "w", encoding="utf-8") as f:
    for k in keys:
        f.write(json.dumps({"key": k, "input": items[k]["input"], "match_mode": items[k]["match_mode"], "keep": keep[k],
                            **{r: res[r][k][0] for r in RUNS}, "v4_prefix_relaxed": res["v4_prefix"][k][1]},
                           ensure_ascii=False) + "\n")
(out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(summary, ensure_ascii=False, indent=1))
