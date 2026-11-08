import argparse
import collections
import json
import re
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--modes", default="log,log~12x3,log~12x4")
a = ap.parse_args()
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(a.tokenizer)
C = Path(a.cache) / a.tag
modes = a.modes.split(",")

R, T = {}, {}

base = modes[0]


def stop_kind(t, score):
    rds = t.get("rounds") or []
    last = (rds[-1].get("output") or "") if rds else ""
    act = last.split("</think>")[-1]
    if t.get("loop_cut") and not CALL.search(act):
        return "loop_cut_no_action"
    if score >= 0.999:
        return "task_complete"
    if t.get("budget_forced"):
        return "budget_forced_stop"
    return "normal_stop"


out = {}

print(json.dumps(out, ensure_ascii=False, indent=1))
