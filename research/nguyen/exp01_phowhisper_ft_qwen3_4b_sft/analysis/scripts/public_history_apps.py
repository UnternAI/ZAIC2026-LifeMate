import os, sys, collections as C
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import OUT, samples
R = samples("train");
train_apps = {a for r in R for a in r["context"]["installed_apps"]}
cnt = C.Counter(c["name"].split(".")[0] for r in P for h in r["history"] if h["role"] == "assistant" for c in h.get("tool_calls", []))
tot = sum(cnt.values()); new = sum(v for k, v in cnt.items() if k not in train_apps and k != "sys")
samp_new = sum(any(c["name"].split(".")[0] not in train_apps | {"sys"} for h in r["history"] if h["role"] == "assistant" for c in h.get("tool_calls", [])) for r in P)
withhist = sum(bool(r["history"]) for r in P)

same = sum(1 for r in R if r["history"] and r["label"]["tool_calls"] and ({c["name"].split(".")[0] for h in r["history"] if h["role"]=="assistant" for c in h.get("tool_calls", [])} & {c["name"].split(".")[0] for c in r["label"]["tool_calls"]} - {"sys"}))

open(OUT / "out" / "public_history_apps.txt", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
