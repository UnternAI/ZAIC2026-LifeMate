import collections
import html
import json
import os
import re
import statistics
import sys
from pathlib import Path


ARMS = ("v75", "en3b")

WORD = re.compile(r"[^\W\d_]+")


def calls_of(msg):
    out = []
    for c in msg.get("tool_calls") or []:
        fn = c.get("function", c)
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                pass
        out.append({"name": fn.get("name", ""), "arguments": args})
    return out


def sample_view(tr, kinds):
    rounds, n_write, n_ask, n_read, thinks = [], 0, 0, 0, []
    for rd in tr["rounds"]:
        msgs = rd.get("new_messages") or []
        a = next((m for m in msgs if m.get("role") == "assistant"), {})
        think = a.get("reasoning_content")
        if think is None:
            o = rd.get("output") or ""
            think = o.split("</think>")[0] if "</think>" in o else o
        calls = calls_of(a)
        for c in calls:
            if c["name"] == "sys.ask_missing_info":
                n_ask += 1
            elif kinds.get(c["name"]) == "write":
                n_write += 1
            else:
                n_read += 1
        thinks.append(think or "")
        rounds.append({"t": think or "", "c": calls, "a": (a.get("content") or "").strip(),
                       "r": [(m.get("content") or "")[:700] for m in msgs if m.get("role") == "tool"]})
    return {"rounds": rounds, "n_write": n_write, "n_ask": n_ask, "n_read": n_read, "thinks": thinks,
            "loop": len(tr.get("loop_cut") or []), "budget": tr.get("budget_forced") or 0, "err": tr.get("error")}


if __name__ == "__main__":
    main()
