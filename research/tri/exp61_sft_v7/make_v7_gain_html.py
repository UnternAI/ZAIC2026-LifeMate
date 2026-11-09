from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from make_gain_html import (CSS, JS, E, fmt_calls, jl, klass, kind, load_catalog, param_class, behaviour,
                            score_sample, think_rounds, tools_of, ava)


def think_text(rounds=None, msgs=None):
    if msgs is not None:
        return [(m.get("reasoning_content") or "") for m in msgs if m.get("role") == "assistant"]
    return [(r.get("output") or "").partition("</think>")[0] for r in rounds or []]


if __name__ == "__main__":
    main()
