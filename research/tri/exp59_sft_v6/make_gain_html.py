from __future__ import annotations

import argparse
import collections
import html
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from analyze_policy import policy_class, kind
from analyze_think_gain import param_class, behaviour
from common.scoring import score_sample
from lifemate.data import load_catalog
from score_stress import ava, _one_param

ASK = "sys.ask_missing_info"
E = html.escape


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def tools_of(root, split):
    cat = json.load(open(root / split / f"{split}_tools_catalog.json", encoding="utf-8"))
    return {t["name"]: t for app in cat["apps"] for t in app["tools"]}, {app["id"] for app in cat["apps"]}


if __name__ == "__main__":
    main()
