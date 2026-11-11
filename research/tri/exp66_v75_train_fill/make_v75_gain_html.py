from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from make_gain_html import CSS, JS, E, behaviour, fmt_calls, jl, klass, think_rounds, tools_of
from make_v7_gain_html import decomp, room, tags, think_text
from common.scoring import token_f1

M = "log~irs+lam+kem+email+variants+12x4"


def msgs_of_rounds(rounds):
    return [m for r in rounds or [] for m in r.get("new_messages") or []]


def english(s):
    L = [c for c in s if c.isalpha()]
    return bool(L) and sum(c.isascii() for c in L) / len(L) >= 0.85


if __name__ == "__main__":
    main()
