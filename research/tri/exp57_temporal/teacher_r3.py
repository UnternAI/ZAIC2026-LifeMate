from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


if __name__ == "__main__":
    main()
