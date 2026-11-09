import argparse
import ast
import collections
import json
from pathlib import Path


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def parse_action(s):
    try:
        return ast.literal_eval(s) if isinstance(s, str) else s
    except Exception:
        return None


if __name__ == "__main__":
    main()
