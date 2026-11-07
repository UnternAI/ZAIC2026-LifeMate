from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.spoken import to_spoken
from asr_numbers import said
from queg_eval import num_params

CALL = re.compile(r"<function=([^>]+)>(.*?)</function>", re.S)
PARAM = re.compile(r"<parameter=([^>]+)>\n?(.*?)\n?</parameter>", re.S)


def nums_of(v):
    try:
        f = float(v)
        return {str(int(f))} if f == int(f) else {str(f).replace(".", "")}
    except (TypeError, ValueError):
        return set()


if __name__ == "__main__":
    main()
