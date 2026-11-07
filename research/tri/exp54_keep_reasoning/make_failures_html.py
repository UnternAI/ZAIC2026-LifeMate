from __future__ import annotations

import argparse
import collections
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from analyze_policy import policy_class
from audit_thinking import measure
from common.scoring import fuzzy_keys, token_f1
from lifemate.lb_score import call_match_lb

E = html.escape
ASK = "sys.ask_missing_info"


def call_str(name, args):
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return f"{name}({json.dumps(args, ensure_ascii=False)})"


def round_calls(rd):
    return [(c["function"]["name"], c["function"].get("arguments")) for m in rd.get("new_messages") or [] if m.get("role") == "assistant"
            for c in m.get("tool_calls") or []]


if __name__ == "__main__":
    main()
