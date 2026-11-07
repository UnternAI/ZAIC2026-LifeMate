from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_numbers import CACHE
from queg_more import DT, cmp_dt, get, pclass, walk


def call_key(name, args):
    return name + json.dumps(args or {}, sort_keys=True, ensure_ascii=False)


if __name__ == "__main__":
    main()
