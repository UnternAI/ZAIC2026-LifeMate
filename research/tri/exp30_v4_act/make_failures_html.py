from __future__ import annotations

import argparse
import html
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_think_gain import behaviour, first_error

E = html.escape


def call_str(c) -> str:
    args = c.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except json.JSONDecodeError:
            pass
    return f"{c['name']}({json.dumps(args, ensure_ascii=False)})"


if __name__ == "__main__":
    main()
