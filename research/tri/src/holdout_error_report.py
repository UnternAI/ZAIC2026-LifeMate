from __future__ import annotations

import argparse
import difflib
import json
import os
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lifemate.asr import load_cache
from lifemate.data import load_catalog, load_split
from lifemate.textnorm import norm


def behaviour(calls):
    return "empty" if not calls else "ask" if any(c["name"] == "sys.ask_missing_info" for c in calls) else "act"


def word_diff(asr: str, ref: str) -> list[list]:

    a, b = norm(asr), norm(ref)
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            out.append(["=", " ".join(a[i1:i2]), ""])
        elif tag == "replace":
            out.append(["~", " ".join(a[i1:i2]), " ".join(b[j1:j2])])
        elif tag == "delete":
            out.append(["-", " ".join(a[i1:i2]), ""])
        else:
            out.append(["+", "", " ".join(b[j1:j2])])
    return out


if __name__ == "__main__":
    main()
