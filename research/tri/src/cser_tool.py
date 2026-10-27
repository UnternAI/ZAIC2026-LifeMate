from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from common.env import load_catalog, load_samples
from common.scoring import behaviour, fuzzy_keys

_NUM = re.compile(r"[+-]?\d+(?:[.,]\d+)?")


def nv(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return tuple(nv(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((k, nv(x)) for k, x in v.items()))
    s = " ".join(unicodedata.normalize("NFC", str(v)).lower().split())
    return float(s.replace(",", ".")) if _NUM.fullmatch(s) else s


def app_of(gold_calls):
    names = [c["name"] for c in gold_calls if not c["name"].startswith("sys.")]
    return names[-1].split(".")[0] if names else "-"


if __name__ == "__main__":
    main()
