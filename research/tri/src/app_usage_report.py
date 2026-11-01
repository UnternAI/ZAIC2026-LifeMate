from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def behaviour(calls):
    return "empty" if not calls else "ask" if any(c["name"] == "sys.ask_missing_info" for c in calls) else "act"


if __name__ == "__main__":
    main()
