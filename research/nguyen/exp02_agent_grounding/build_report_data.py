import argparse, collections, difflib, json, re, sys, unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent

from textnorm import norm
from lifemate.data import load_catalog, load_jsonl, load_split

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True); ap.add_argument("--tag", default="ground")
ap.add_argument("--oracle", default="oracle_ground"); ap.add_argument("--public", default="step1_ground")
a = ap.parse_args()
out = HERE / "out"


items = {x["id"]: x for x in load_split(a.root, "train")}
cat = load_catalog(a.root, "train")


def toks(s):

    return norm(unicodedata.normalize("NFC", s or ""), score=False).split()


def diff(gold, asr):

    g, h = toks(gold), toks(asr)
    res = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=g, b=h, autojunk=False).get_opcodes():
        if op == "equal":
            res.append(["=", " ".join(g[i1:i2])])
        else:
            if i2 > i1:
                res.append(["-", " ".join(g[i1:i2])])
            if j2 > j1:
                res.append(["+", " ".join(h[j1:j2])])
    errs = sum(max(i2 - i1, j2 - j1) for op, i1, i2, j1, j2 in difflib.SequenceMatcher(a=g, b=h, autojunk=False).get_opcodes() if op != "equal")
    return res, errs, len(g)


rows = []
for i, s in S.items():
    o, x = O[i], items[i]
    turns = []
    asr_err = asr_n = 0
    for t in s["turns"]:
        d, e, n = diff(t.get("gold"), t.get("asr"))
        asr_err += e; asr_n += n
        turns.append({"gold": t.get("gold"), "asr": t.get("asr"), "diff": d, "errs": e, "final": t is s["turns"][-1]})
    hist = []
    for h in x.get("history", []):
        if h["role"] == "assistant":
            hist.append({"text": h.get("text", ""), "calls": [f'{c["name"]} {json.dumps(c.get("arguments", {}), ensure_ascii=False)}' for c in h.get("tool_calls") or []]})
    rows.append({
        "id": i, "score": s["score"], "oracle_score": o["score"], "hash_ok": s["hash_ok"],
        "gold_beh": s["gold_behaviour"], "pred_beh": s["pred_behaviour"], "cat": category(s),
        "cause": cause(s, o, asr_err), "asr_wer": round(100 * asr_err / max(asr_n, 1), 1),
        "time": x["context"]["current_time"], "apps": sorted(x["context"]["installed_apps"]),
        "turns": turns, "assistant_history": hist,
        "steps": steps(T.get(i, {}), s["pred_call_status"]),
        "gold": [{"call": c["name"], "args": c.get("arguments", {}), "kind": cat.get(c["name"], {}).get("kind", "?")} for c in x["label"]["tool_calls"]],
        "missing": [c["name"] + " " + json.dumps(c.get("arguments", {}), ensure_ascii=False) for c in s["missing_gold_calls"]],
    })
rows.sort(key=lambda r: (r["score"], r["id"]))


train_apps = {c.split(".")[0] for c in cat}
beh = collections.Counter(r["pred_behaviour"] for r in P)
ncalls = collections.Counter(min(len(r["pred_calls"] or []), 7) for r in P)
unseen_calls = collections.Counter(c["name"].split(".")[0] for r in P for c in r["pred_calls"] or [] if c["name"].split(".")[0] not in train_apps)
has_unseen = [r for r in P if set(pub_items[r["id"]]["context"]["installed_apps"]) - train_apps]
beh_unseen = collections.Counter(r["pred_behaviour"] for r in has_unseen)
beh_seen = collections.Counter(r["pred_behaviour"] for r in P if r not in has_unseen)

print(json.dumps(summary, ensure_ascii=False)[:1500])
print(json.dumps(public, ensure_ascii=False)[:1200])
