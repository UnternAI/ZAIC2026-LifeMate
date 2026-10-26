import os, sys, json, subprocess, random
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import DATA, OUT, samples, tools_by_name, zaic

zt = zaic("train"); T = tools_by_name("train"); R = samples("train")
(OUT / "out").mkdir(exist_ok=True)
random.seed(0)

def kind(n): return T[n]["kind"]

def variants(r):
    G = r["label"]["tool_calls"]
    inst = [t for a in r["context"]["installed_apps"].values() for t in a["tools"]]
    reads_inst = [t for t in inst if kind(t) == "read" and not T[t]["parameters"].get("required")]
    extra = random.choice(reads_inst) if reads_inst else None
    return {
        "empty": [],
        "gold": G,
        "gold_no_reads": [c for c in G if kind(c["name"]) != "read"],
        "gold_plus_1_extra_read": G + ([{"name": extra, "arguments": {}}] if extra else []),
        "gold_plus_1_rejected_call": G + [{"name": "sms.send", "arguments": {}}],
        "gold_drop_ask": [c for c in G if c["name"] != "sys.ask_missing_info"],
        "gold_reads_only": [c for c in G if kind(c["name"]) == "read"],
        "gold_dup_first_read": (G[:1] + G if G and kind(G[0]["name"]) == "read" else G),
    }

files = {}
for r in R:
    for name, calls in variants(r).items():
        env = zt.ToolEnv("train", r["id"], root=DATA)
        for c in calls: env.call(c["name"], c.get("arguments") or {})
        files.setdefault(name, []).append(json.dumps({"id": r["id"], "tool_calls": env.get_tool_calls(), "state_hash": env.get_state_hash()}, ensure_ascii=False))
here = os.path.dirname(os.path.abspath(__file__))
for name, lines in files.items():
    p = OUT / "out" / f"sub_{name}.jsonl"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    for flags in ([], ["--literal-empty"]):
        res = subprocess.run([sys.executable, "-I", "-X", "utf8", os.path.join(here, "score.py"), str(p), *flags], capture_output=True, text=True)
        print(f"{name:28s} {' '.join(flags):16s} {res.stdout.strip()} {res.stderr.strip()[-300:]}")
