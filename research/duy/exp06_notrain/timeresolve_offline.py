from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent


sys.path.insert(0, str(HERE))

from timeresolve import TimeChecker, temporal_params, shape_of_value


def variant_inputs(s: dict, variant: str) -> tuple[str, list]:
    text, hist = s["audio_text"], s.get("history") or []
    if variant.startswith("asr"):
        text = asr_like(text)
        hist = [dict(t, audio_text=asr_like(t["audio_text"])) if t.get("role") == "user" and t.get("audio_text")
                else t for t in hist]
    if variant.endswith("nohist"):
        hist = []
    return text, hist


class Tool:


    def __init__(self, spec):
        self.spec = spec

    real = property(lambda s: s.spec["name"])
    kind = property(lambda s: s.spec.get("kind", ""))
    props = property(lambda s: (s.spec.get("parameters") or {}).get("properties") or {})
    required = property(lambda s: list((s.spec.get("parameters") or {}).get("required") or []))
    xref = property(lambda s: [k for k, v in s.props.items() if v.get("x-ref")])


def shape_label(v) -> str:
    s = shape_of_value(v)
    if s is None:
        return "other"
    if s.kind == "datetime":
        return f"datetime(sec={s.seconds},offset={s.offset})"
    return s.kind + ("" if s.kind != "time" or s.hour2 else "(H:MM)")


def strip_sec(v: str) -> str:
    return re.sub(r"T(\d{2}:\d{2}):\d{2}", r"T\1", v)


def perturb(g: str) -> list[tuple[str, str]]:

    out = []
    m = re.match(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2}):(\d{2})([+-]\d{2}:\d{2})$", g)
    if m:
        d = datetime.fromisoformat(g)
        for label, delta in (("am_pm_12h", timedelta(hours=12 if d.hour < 12 else -12)), ("day_+1", timedelta(days=1)),
                             ("day_-1", timedelta(days=-1)), ("week_+7", timedelta(days=7))):
            out.append((label, (d + delta).isoformat()))
        out.append(("format_no_seconds", f"{m.group(1)}T{m.group(2)}{m.group(4)}"))
        out.append(("format_no_offset", f"{m.group(1)}T{m.group(2)}:{m.group(3)}"))
    elif re.match(r"^\d{4}-\d{2}-\d{2}$", g):
        d = date.fromisoformat(g)
        out += [("day_+1", (d + timedelta(days=1)).isoformat()), ("day_-1", (d - timedelta(days=1)).isoformat()),
                ("week_+7", (d + timedelta(days=7)).isoformat())]
    elif re.match(r"^\d{2}:\d{2}$", g):
        h, mi = map(int, g.split(":"))
        out.append(("am_pm_12h", f"{(h + 12) % 24:02d}:{mi:02d}"))
    return out


S_TZ = "Asia/Ho_Chi_Minh"


class _StressTool:
    def __init__(self, spec):
        self.spec = spec

    real = property(lambda s: s.spec["name"])
    kind = property(lambda s: s.spec["kind"])
    props = property(lambda s: s.spec["parameters"]["properties"])
    required = property(lambda s: s.spec["parameters"]["required"])
    xref = property(lambda s: [k for k, v in s.props.items() if v.get("x-ref")])


def stress(asr: bool = False) -> dict:

    res, rows = Counter(), []
    for cid, tk, nk, text, want in S_CASES:
        ctx = {"current_time": S_NOW[nk], "timezone": S_TZ}
        tool = _StressTool(S_TOOLS[tk])
        txt = asr_like(text) if asr else text
        try:
            vals, _, why = TimeChecker("verify", ctx, txt, []).expected(tool, S_PARAM[tk], None)
        except Exception as e:
            res["crash"] += 1
            rows.append({"id": cid, "outcome": "crash", "expect": want, "got": None, "why": type(e).__name__})
            continue
        if not vals:
            o = "abstain"
        elif want is None:
            o = "overconfident" if len(vals) == 1 else "abstain_multi"
        elif len(vals) == 1:
            o = "correct" if vals[0] == want else "wrong"
        else:
            o = "contains" if want in vals else "wrong"
        res[o] += 1
        if o in ("wrong", "overconfident"):
            rows.append({"id": cid, "outcome": o, "expect": want, "got": vals, "why": why})
    n_val = sum(1 for c in S_CASES if c[4] is not None)
    answered = res["correct"] + res["contains"] + res["wrong"]
    return {"n": len(S_CASES), "n_with_value": n_val, "outcomes": dict(res),
            "single_correct_rate": round(res["correct"] / n_val, 4),
            "accuracy_on_answered": round((res["correct"] + res["contains"]) / answered, 4) if answered else None,
            "bad": rows}


if __name__ == "__main__":
    main()
