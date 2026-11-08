from __future__ import annotations

import argparse
import ast
import collections
import json
from pathlib import Path


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


if __name__ == "__main__":
    main()
