from __future__ import annotations

import argparse
import collections
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from harness_audit import M, ptype
from make_gain_html import behaviour, jl, kind, tools_of


def calls_of(msgs):
    out = []
    for m in msgs:
        if m.get("role") == "assistant":
            for c in m.get("tool_calls") or []:
                f = c.get("function", c)
                a = f.get("arguments")
                if isinstance(a, str):
                    try:
                        a = json.loads(a)
                    except Exception:
                        a = {}
                out.append({"name": f.get("name"), "arguments": a or {}})
    return out


if __name__ == "__main__":
    main()
