from __future__ import annotations

import argparse
import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from analyze_think_gain import param_class
from lifemate.spoken import to_spoken

ASK = "sys.ask_missing_info"
TOK = re.compile(r"\w+")


def toks(s) -> list[str]:
    return TOK.findall(unicodedata.normalize("NFC", str(s)).lower())


def contains(hay: str, v) -> bool:

    if v is None or v == "" or v == []:
        return False
    vals = v if isinstance(v, list) else [v]
    ht = " " + " ".join(toks(hay)) + " "
    for x in vals:
        for form in {str(x), to_spoken(str(x))}:
            t = " ".join(toks(form))
            if t and (" " + t + " ") in ht:
                return True
    return False


def beh(calls):
    return "empty" if not calls else ("ask" if any(c["name"] == ASK for c in calls) else "act")


def tool_texts(trace: dict | None) -> str:

    if not trace:
        return ""
    out = []
    rounds = trace.get("rounds")
    for rd in rounds if isinstance(rounds, list) else []:
        if isinstance(rd, dict):
            out += [m.get("content") or "" for m in rd.get("new_messages") or [] if m.get("role") == "tool"]
    for m in trace.get("messages") or []:
        if m.get("role") == "tool":
            out.append(m.get("content") or "")
    return "\n".join(out)


if __name__ == "__main__":
    main()
