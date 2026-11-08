import argparse
import collections
import json
import re
import sys
import unicodedata
from pathlib import Path

from analyze_think_gain import f1, param_class


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def norm(s):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", str(s)).lower()))


def tools_of(root, split):
    cat = json.load(open(root / split / f"{split}_tools_catalog.json", encoding="utf-8"))
    return {t["name"]: t for app in cat["apps"] for t in app["tools"]}


def best_match(g, cands):
    ga = g.get("arguments") or {}
    return max(cands, key=lambda c: sum((c.get("arguments") or {}).get(k) == v for k, v in ga.items())) if cands else None


if __name__ == "__main__":
    main()
