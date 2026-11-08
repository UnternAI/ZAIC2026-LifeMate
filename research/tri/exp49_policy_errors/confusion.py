import argparse
import collections
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--cache", type=Path)
ap.add_argument("--public", default="")
ap.add_argument("--holdout-dir", type=Path)
ap.add_argument("--holdout-scores", type=Path)
a = ap.parse_args()


def beh(calls):
    return "empty" if not calls else ("ask" if any(c["name"] == "sys.ask_missing_info" for c in calls) else "act")
