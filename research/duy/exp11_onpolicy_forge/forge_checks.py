from __future__ import annotations

import datetime as dt
import json
import os
import re


DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})")


def weekdays_in(text: str) -> set[int]:
    return {WEEKDAYS[m.group(1).lower()] for m in WD_RE.finditer(text or "")}


def dates_in(args) -> list[dt.date]:
    out = []
    for v in (args.values() if isinstance(args, dict) else []):
        for s in (v if isinstance(v, list) else [v]):
            if isinstance(s, str):
                for m in DATE_RE.finditer(s):
                    try:
                        out.append(dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
                    except ValueError:
                        pass
    return out


def spoken_numbers(text: str, itn) -> set[str]:

    t = itn(text) if itn else text
    toks = t.replace(",", " ").split()
    out = set()
    i = 0
    while i < len(toks):
        tok = toks[i].strip(".;:!?()\"'")
        if tok.isdigit():
            out.add(tok)
            val, j, used = int(tok), i + 1, False
            while j < len(toks) and toks[j].lower().strip(".,") in SCALE:
                val *= SCALE[toks[j].lower().strip(".,")]
                used = True
                j += 1
                if j < len(toks) and toks[j].strip(".,").isdigit() and j + 1 < len(toks) \
                        and toks[j + 1].lower().strip(".,") in SCALE:
                    val += int(toks[j].strip(".,")) * SCALE[toks[j + 1].lower().strip(".,")]
                    j += 2
            if used:
                out.add(str(val))
            i = j if used else i + 1
        else:
            i += 1
    return out


def near_miss(a: str, b: str) -> bool:
    if a == b:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if abs(len(a) - len(b)) == 1:
        s, l = (a, b) if len(a) < len(b) else (b, a)
        return any(l[:k] + l[k + 1:] == s for k in range(len(l)))
    return False


def install(src_path, kinds: set[str]) -> None:

    import sys
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))
    from lifemate import agent as agent_mod
    from lifemate.asr_post import itn

    orig_start = agent_mod.Agent.start

    def start(self, item, env, texts):
        ep = orig_start(self, item, env, texts)
        orig_validate, blocked, catalog = env.validate, set(), self.catalog

        def validate(name, args, *x, **kw):
            v = orig_validate(name, args, *x, **kw)
            if not v.get("ok") or (catalog.get(name) or {}).get("kind") != "write":
                return v
            key = name + json.dumps(args, sort_keys=True, ensure_ascii=False)
            if key in blocked:
                return v
            msg = None
            if "weekday" in kinds:
                msg = check_weekday(ep.query, args)
            if msg is None and "numcopy" in kinds:

                ev = json.dumps([item.get("context"), item.get("history"),
                                 [m for m in ep.messages if m.get("role") != "assistant"]], ensure_ascii=False)
                msg = check_numcopy(ep.query, ev, args, itn)
            if msg:
                blocked.add(key)
                ep.hint_state.setdefault("forge_checks", []).append({"tool": name, "msg": msg})
                if os.environ.get("FORGE_CHECKS_LOG"):
                    with open(os.environ["FORGE_CHECKS_LOG"], "a", encoding="utf-8") as f:
                        f.write(json.dumps({"id": item["id"], "round": ep.rounds, "tool": name, "args": args, "msg": msg},
                                           ensure_ascii=False) + "\n")
                return {"ok": False, "error": msg}
            return v

        env.validate = validate
        return ep

    agent_mod.Agent.start = start
