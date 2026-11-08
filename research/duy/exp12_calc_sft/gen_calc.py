from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

from calctool import calc
from simpleeval import simple_eval
from think_factory import teacher as T

O = REPO / "outputs" / "duy_exp12"
DT_LIT = re.compile(r"""dt\(\s*(["'])([^"']+)\1\s*\)""")
DUR = re.compile(r"\b(minutes|hours|days)\(([^()]*)\)")


META = re.compile(r"\b(brief|target value|training|teacher|dataset|gold (?:value|answer|call|label))\b", re.I)


def vi_share(text: str) -> float:

    letters = [c for c in QUOTED.sub(" ", text).lower() if c.isalpha()]
    return sum(c in VI_MARKS for c in letters) / len(letters) if letters else 0.0


def visible_text(it: dict) -> str:
    return json.dumps({k: it.get(k) for k in ("now", "request", "history", "results")}, ensure_ascii=False)


def plausible(expr: str, value: str, it: dict | None = None) -> str | None:

    if value in expr:
        return "answer_literal"
    tv = parse_dt(value)
    seen = visible_text(it) if it is not None else None
    for _, lit in DT_LIT.findall(expr):
        d = parse_dt(lit)
        if d is not None and tv is not None and d == tv:
            return "answer_as_dt"
        if seen is not None and d is not None and d.date().isoformat() not in seen:
            return f"base date {d.date().isoformat()} is not in the input (use now + days(n))"
    body = DT_LIT.sub("X", expr)
    if not re.search(r"[-+*/]|\b(minutes|hours|days|mins)\(", body):
        return "no_operation"
    for unit, arg in DUR.findall(expr):
        try:
            n = abs(float(simple_eval(arg)))
        except Exception:
            return f"{unit}() argument must be plain arithmetic"
        if n > LIMITS[unit]:
            return f"implausible_{unit}"
    return None


def check(obj, it: dict) -> tuple[str | None, list]:
    if not isinstance(obj, dict):
        return "reply is not one JSON object", []
    raw = obj.get("exprs")
    if not isinstance(raw, list) or not all(isinstance(e, dict) for e in raw):
        return "exprs must be a list of {\"arg\", \"expr\"} objects", []
    exprs = {e.get("arg"): e.get("expr") for e in raw}
    out = []
    for t in it["targets"]:
        ex = exprs.get(t["arg"])
        if not isinstance(ex, str):
            return f"missing expression for {t['arg']}", []
        r = calc(ex, it["now"])
        if not r.get("ok"):
            return f"calc error for {t['arg']}: {r.get('error')}", []
        if str(r.get("result")) != t["value"]:
            return f"{t['arg']}: calc gives {r.get('result')}, target is {t['value']}", []
        issue = plausible(ex, t["value"], it)
        if issue:
            return f"{t['arg']}: {issue}", []
        out.append({"arg": t["arg"], "expr": ex})
    tc, ta = obj.get("thinking_calc"), obj.get("thinking_after")
    if not isinstance(tc, str) or not isinstance(ta, str) or not tc.strip() or not ta.strip():
        return "thinking_calc and thinking_after must be non-empty strings", []
    tc, ta = tc.strip(), ta.strip()
    if any(t["value"] in tc for t in it["targets"]):
        return "thinking_calc states the final value", []
    if CJK.search(tc + ta) or vi_share(tc) > 0.2 or vi_share(ta) > 0.2:
        return "thoughts must be in English (quote the user's Vietnamese words in double quotes)", []
    if META.search(tc + " " + ta):
        return "thoughts talk about the brief / training", []
    return None, out


def read_jsonl(path: Path) -> list[dict]:

    out = []
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out


if __name__ == "__main__":
    main()
