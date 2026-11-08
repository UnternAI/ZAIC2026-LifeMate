from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

from analyze_think_gain import behaviour, first_error

ASK = "sys.ask_missing_info"


def kind(tools, c):
    return "ask" if c["name"] == ASK else (tools.get(c["name"]) or {}).get("kind")


def canon(c):
    return (c["name"], json.dumps(c.get("arguments") or {}, sort_keys=True, ensure_ascii=False))


if __name__ == "__main__":
    main()
