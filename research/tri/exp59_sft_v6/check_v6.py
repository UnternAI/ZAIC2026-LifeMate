import argparse
import collections
import hashlib
import json
from pathlib import Path


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def diff_rows(old, new):
    o, n = jl(old), jl(new)
    assert len(o) == len(n), (len(o), len(n))
    ch = sum(1 for x, y in zip(o, n) if x != y)
    prompt_ch = sum(1 for x, y in zip(o, n) if x["segments"][0] != y["segments"][0])
    return ch, prompt_ch


if __name__ == "__main__":
    main()
