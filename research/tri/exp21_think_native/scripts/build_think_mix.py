import argparse
import json
import random
import re
from pathlib import Path

PARAMS = re.compile(r"<function=sys\.ask_missing_info>.*?<parameter=params>\n(.*?)\n</parameter>", re.S)


def ask_ok(row):
    return all(len(json.loads(p)) == 1 for t, l in row["segments"] if l for p in PARAMS.findall(t))


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


if __name__ == "__main__":
    main()
