import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from prepare_sft import apps_called


ap = argparse.ArgumentParser()
ap.add_argument("--root", type=Path, required=True)
ap.add_argument("--configs", type=Path, required=True)
a = ap.parse_args()


h0 = {line.strip() for line in open(a.configs / "holdout_0.txt", encoding="utf-8") if line.strip()}
ev = [x for x in items if x["id"] not in h0 and apps_called(x) & set(APPS)]
(a.configs / "lao_apps.txt").write_text("\n".join(APPS) + "\n", encoding="utf-8")
(a.configs / "lao_eval.txt").write_text("\n".join(x["id"] for x in ev) + "\n", encoding="utf-8")


def beh(x):
    calls = x["label"]["tool_calls"]
    return "empty" if not calls else "ask" if any(c["name"] == "sys.ask_missing_info" for c in calls) else "act"


print("theo app:", dict(Counter(app for x in ev for app in apps_called(x) & set(APPS))))
