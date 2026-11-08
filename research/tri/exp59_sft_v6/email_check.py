import argparse
import json
import re
from pathlib import Path

EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def emails_in_calls(calls):
    out = []
    for c in calls:
        for k, v in (c.get("arguments") or {}).items():
            vals = v if isinstance(v, list) else [v]
            for x in vals:
                if isinstance(x, str) and "@" in x:
                    out.append((c["name"], k, x))
    return out


if __name__ == "__main__":
    main()
