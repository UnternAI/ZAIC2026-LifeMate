from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import random
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

SEEDS = range(5)
ISO = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2})?")
ASK = "sys.ask_missing_info"


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def behaviour(x):
    c = x["label"]["tool_calls"]
    return "empty" if not c else ("ask" if c[-1]["name"] == ASK else "act")


def dist(values):
    c = Counter(values)
    n = sum(c.values())
    return {k: v / n for k, v in c.items()}


def tvd(p, q):
    return 0.5 * sum(abs(p.get(k, 0) - q.get(k, 0)) for k in set(p) | set(q))


def flat(o):
    if isinstance(o, dict):
        for v in o.values():
            yield from flat(v)
    elif isinstance(o, list):
        for v in o:
            yield from flat(v)
    else:
        yield o


def words(s):
    return re.findall(r"\w+", s.lower())


class Ctx:
    def __init__(self, catalog):
        self.kind = {t["name"]: t["kind"] for a in catalog["apps"] for t in a["tools"]}
        self.kind[ASK] = "ask"

    def role(self, name):
        return {"read": "R", "write": "W", "ask": "A"}.get(self.kind.get(name), "?")


def time_of(x):
    return dt.datetime.fromisoformat(x["context"]["current_time"])


def hist_turns(x, role):
    return [h for h in x["history"] if h["role"] == role]


def hist_text(h):
    return h.get("audio_text") or h.get("text") or ""


def tool_share(D):
    return dist(c["name"] for x in D for c in x["label"]["tool_calls"])


def app_share(D):
    return dist(c["name"].split(".")[0] for x in D for c in x["label"]["tool_calls"])


def dependent_share(D):
    dep = tot = 0
    for x in D:
        seen = set()
        for i, (c, r) in enumerate(zip(x["label"]["tool_calls"], x["label"]["tool_results"])):
            if i and c["name"] != ASK:
                tot += 1
                vals = [str(v) for v in flat(c["arguments"]) if isinstance(v, (str, int)) and len(str(v)) >= 3]
                dep += any(v in seen for v in vals)
            seen.update(str(v) for v in flat(r) if isinstance(v, (str, int)) and len(str(v)) >= 3)
    return dep / max(tot, 1)


def read_result_items(D, ctx):
    n = []
    for x in D:
        for c, r in zip(x["label"]["tool_calls"], x["label"]["tool_results"]):
            if ctx.role(c["name"]) == "R" and isinstance(r, dict):
                ls = [v for v in r.values() if isinstance(v, list)]
                if ls:
                    n.append(len(ls[0]))
    return st.mean(n) if n else 0


def jaccard_near_dup(D, thr=0.5):

    sh = []
    for x in D:
        w = words(x["audio_text"])
        sh.append({tuple(w[i:i + 3]) for i in range(max(1, len(w) - 2))})
    inv = defaultdict(list)
    for i, s in enumerate(sh):
        for g in s:
            inv[g].append(i)
    hit = 0
    for i, s in enumerate(sh):
        cand = Counter(j for g in s for j in inv[g] if j != i)
        for j, inter in cand.items():
            if inter / (len(s) + len(sh[j]) - inter) >= thr:
                hit += 1
                break
    return hit / len(D)


def scalars(D, ctx):
    wl = [len(words(x["audio_text"])) for x in D]
    return {
        "mean_calls": st.mean(len(x["label"]["tool_calls"]) for x in D),
        "mean_req_words": st.mean(wl),
        "mean_installed_apps": st.mean(len(x["context"]["installed_apps"]) for x in D),
        "mean_installed_tools": st.mean(sum(len(v["tools"]) for v in x["context"]["installed_apps"].values()) for x in D),
        "mean_history_turns": st.mean(sum(h["role"] == "user" for h in x["history"]) for x in D),
        "mean_history_user_words": st.mean([len(words(hist_text(h))) for x in D for h in hist_turns(x, "user")] or [0]),
        "mean_history_assistant_words": st.mean([len(words(hist_text(h))) for x in D for h in hist_turns(x, "assistant")] or [0]),
        "history_assistant_question_share": st.mean(["?" in hist_text(h) for x in D for h in hist_turns(x, "assistant")] or [0]),
        "history_calls_per_assistant_turn": st.mean([len(h.get("tool_calls") or []) for x in D for h in hist_turns(x, "assistant")] or [0]),
        "dependent_call_share": dependent_share(D),
        "args_per_call": st.mean(len(c["arguments"]) for x in D for c in x["label"]["tool_calls"]),
        "write_share_of_calls": sum(ctx.role(c["name"]) == "W" for x in D for c in x["label"]["tool_calls"]) / max(1, sum(len(x["label"]["tool_calls"]) for x in D)),
        "read_result_list_len": read_result_items(D, ctx),
        "tool_results_chars_median": st.median(len(json.dumps(x["label"]["tool_results"], ensure_ascii=False)) for x in D),
    }


def flag_dist(d):
    return "MAJOR" if d >= 0.15 else ("minor" if d >= 0.07 else "")


def flag_rel(a, b):
    if not a:
        return ""
    r = abs(b - a) / abs(a)
    return "MAJOR" if r >= 0.4 else ("minor" if r >= 0.2 else "")


def fmt_dist(p, k=6):
    return ", ".join(f"{a}:{100 * v:.0f}" for a, v in sorted(p.items(), key=lambda z: -z[1])[:k])


if __name__ == "__main__":
    main()
