import json, sys, wave, statistics as st, collections as C
from pathlib import Path
from datetime import datetime

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
Cn = C.Counter


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def q(vals, ps=(0, 25, 50, 75, 90, 95, 99, 100)):
    v = sorted(vals)
    if not v:
        return {}
    out = {}
    for p in ps:
        i = min(len(v) - 1, max(0, round(p / 100 * (len(v) - 1))))
        out[f"p{p}"] = v[i]
    out["mean"] = round(st.mean(v), 3)
    out["n"] = len(v)
    return out


def hist(vals, edges):
    h = [0] * (len(edges) - 1)
    for x in vals:
        for i in range(len(edges) - 1):
            if edges[i] <= x < edges[i + 1] or (i == len(edges) - 2 and x >= edges[-1]):
                h[i] += 1
                break
    return {"edges": edges, "counts": h}


def wav_info(p):
    try:
        with wave.open(str(p), "rb") as w:
            return w.getnframes() / w.getframerate(), w.getframerate(), w.getnchannels(), w.getsampwidth()
    except Exception as e:
        return None


R = {}

catalogs = {}

tr_apps = {a["id"] for a in catalogs["train"]["apps"]}

tr_tools = {t["name"] for a in catalogs["train"]["apps"] for t in a["tools"]}

tool_kind = {t["name"]: t["kind"] for s in catalogs for a in catalogs[s]["apps"] for t in a["tools"]}
app_group = {a["id"]: a.get("group") for s in catalogs for a in catalogs[s]["apps"]}

param_stats = Cn()

R["schema_ext"] = dict(param_stats)


R["version"] = (ROOT / "VERSION").read_text(encoding="utf-8").strip().splitlines()
OUT.write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
print("done")
