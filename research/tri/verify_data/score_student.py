from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from common.scoring import call_match
from lifemate.toolcall import parse_output


def judge(it, row):
    if row.get("finish") == "length" and not row.get("forced_close"):
        return False
    calls, _ = parse_output(row["output"].rsplit("</think>", 1)[-1], it["catalog"])
    g = it["gold"]
    if not g:
        return not calls
    return len(calls) == 1 and call_match({"name": calls[0][0], "arguments": calls[0][1]}, g, it["catalog"])


if __name__ == "__main__":
    main()
