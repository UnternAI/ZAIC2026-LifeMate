from __future__ import annotations

import json
import os
import re
import unicodedata
from datetime import datetime, timedelta

CH_PER_TOK = 3.2


def _rows(obj):

    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v) and any("id" in x for x in v):
                out.append((k, v))
    return out


def _label(r):
    for k in LABEL_KEYS:
        if isinstance(r.get(k), str) and r[k]:
            return r[k]
    return ""


def _attr(r):
    out = []
    for k in ATTR_KEYS:
        if k in r and not isinstance(r[k], (dict, list)):
            out.append(f"{k}={_short(r[k], 22)}")
        elif k == "state" and isinstance(r.get(k), dict):
            out.append("state=" + _short({a: b for a, b in r[k].items() if a in ("power", "mode", "status", "cycle")}, 40))
        if len(out) >= 3:
            break
    return out


def clauses(query: str) -> list[str]:
    parts = [p.strip(" ,.") for p in CONNECT.split(query) if p and len(p.strip(" ,.")) >= 8]
    return parts[:6]


def short_call(name: str, args) -> str:
    a = json.dumps(args, ensure_ascii=False) if args else ""
    return f"{name}({a[:70]})"


def _executed(ep, catalog):
    out = []
    for m in ep.messages:
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                f = c.get("function", {})
                n = f.get("name")
                if n == "sys.ask_missing_info" or (catalog.get(n) or {}).get("kind") == "write":
                    out.append((n, f.get("arguments")))
    return out


def apply(agent, ep, msgs, level):

    if not BLOCKS or level > 0:
        return msgs
    msgs = [dict(m) for m in msgs]
    cat = agent.catalog
    if "T" in BLOCKS and msgs[0]["role"] == "system":
        ctx = ep.item["context"]
        now = ctx["current_time"]
        msgs[0]["content"] = msgs[0]["content"].rstrip() + "\n" + time_plus(now, "")
    cur0 = len(msgs) - len(ep.messages)
    if "L" in BLOCKS or "R" in BLOCKS:
        add = []
        if "L" in BLOCKS:
            add.append(ledger(ep.query, _executed(ep, cat)))
        if "R" in BLOCKS:
            reads = {(m.get("tool_calls") or [{}])[0].get("function", {}).get("name", "").split(".")[0] for m in ep.messages if m.get("role") == "assistant"}
            add.append(referent(ep.query, cat, reads))
        add = "\n".join(a for a in add if a)
        if add:
            msgs[cur0]["content"] = msgs[cur0]["content"] + "\n\n" + add
    if "E" in BLOCKS:

        last_asst = max((i for i, m in enumerate(msgs) if m["role"] == "assistant"), default=-1)
        budget = 600
        for i in range(last_asst + 1, len(msgs)):
            m = msgs[i]
            if m["role"] != "tool":
                continue
            tab = entity_table(m["content"], ep.query, min(350, budget))
            if tab:
                budget -= int(len(tab) / CH_PER_TOK)
                m["content"] = m["content"] + "\n\n" + tab
    return msgs


def install(agent_mod):

    orig = agent_mod.Agent.messages

    def messages(self, ep, level=0):
        msgs, tools = orig(self, ep, level)
        return apply(self, ep, msgs, level), tools

    agent_mod.Agent.messages = messages
