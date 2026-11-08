import argparse
import json
import re
from pathlib import Path

DT = re.compile(r"T(\d{2}:\d{2})")


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def times(calls):
    return [m.group(1) for c in calls for v in (c.get("arguments") or {}).values() for m in [DT.search(str(v))] if m]


if __name__ == "__main__":
    main()
