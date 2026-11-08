from __future__ import annotations

import argparse
import collections
import html
import json
import re
import sys
import unicodedata
from pathlib import Path

from analyze_policy import kind as kind_of, policy_class


E = html.escape


def norm(s: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", str(s)).lower()))


def keywords(call: dict) -> list[str]:
    name = call["name"]
    kws = [name.lower()]
    fn = name.split(".")[-1].lower()
    if fn not in GENERIC and len(fn) > 3:
        kws.append(fn.replace("_", " "))
        kws.append(fn)
    for v in (call.get("arguments") or {}).values():
        vals = v if isinstance(v, list) else [v]
        for x in vals:
            if isinstance(x, str) and len(x) >= 3 and not re.search(r"[_@/]|\d", x) and len(x) <= 60:
                kws.append(x.lower())
    return kws


def hits(th: str, kws: list[str]) -> list[str]:
    t, tn = th.lower(), norm(th)
    return [k for k in kws if k in t or (norm(k) and f" {norm(k)} " in f" {tn} ")]


def mark(text: str, kws: list[str]) -> str:
    out = E(text)
    for k in sorted(set(kws), key=len, reverse=True):
        if k:
            out = re.sub(re.escape(E(k)), lambda m: f"<mark>{m.group(0)}</mark>", out, flags=re.I)
    return out


if __name__ == "__main__":
    main()
