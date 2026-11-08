import argparse
import collections
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_policy import policy_class

ap = argparse.ArgumentParser()
ap.add_argument("--cache", type=Path, required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--root", type=Path, required=True)
a = ap.parse_args()

tools = {t["name"]: t for app in pcat["apps"] for t in app["tools"]}

rows = json.load(open(a.cache / a.tag / "rows_log.json", encoding="utf-8"))

st = collections.defaultdict(collections.Counter)
