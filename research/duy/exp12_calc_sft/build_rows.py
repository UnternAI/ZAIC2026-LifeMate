from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from calctool import CALC_TOOL, calc
from gates import CUE, g1_message, perturb_time
from thinking import after_thinking, calc_thinking
from gen_calc import plausible
from rows import REPO, calc_tool_spec, load_capture, load_tokenizer, load_v5d, render_prompt, render_target, sha

O = REPO / "outputs" / "duy_exp12"


def recheck_issue(expr: str, value: str) -> str | None:

    issue = plausible(expr, value)
    return None if issue == "implausible_minutes" and re.search(r"minutes\(\s*\d{1,3}\s*\)", expr) else issue


def same_value(gold_arg, value: str) -> bool:

    if isinstance(gold_arg, str):
        return gold_arg == value
    try:
        return float(gold_arg) == float(value)
    except (TypeError, ValueError):
        return False


def v5d_thinking(row: dict | None) -> str | None:

    if row is None or len(row["segments"]) != 2 or not row["segments"][1][1]:
        return None
    head, sep, _ = row["segments"][1][0].partition("\n</think>")
    return head.strip() or None if sep else None


def target_segs(tok, msgs, tools, calls, reasoning: str | None) -> list:

    t = render_target(tok, msgs, tools, "", calls, reasoning)
    if reasoning:
        return [[t, 1]]
    head, sep, act = t.partition("</think>")
    if head.strip() or not sep:
        raise ValueError("empty reasoning should render as '\\n</think>'")
    return [[head + sep, 0], [act, 1]]


if __name__ == "__main__":
    main()
