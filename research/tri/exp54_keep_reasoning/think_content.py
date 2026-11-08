import argparse
import collections
import json
import re

ap = argparse.ArgumentParser()
ap.add_argument("--sft", required=True)
ap.add_argument("--train", required=True)
ap.add_argument("--catalog", required=True)
a = ap.parse_args()


cat = json.load(open(a.catalog, encoding="utf-8"))
kind = {t["name"]: t.get("kind") for app in cat["apps"] for t in app["tools"]}
labels = {x["id"]: x["label"]["tool_calls"] for x in map(json.loads, open(a.train, encoding="utf-8"))}


def mentions(th, name):
    t = th.lower()
    return name.lower() in t or re.search(r"\b" + re.escape(name.split(".")[-1].lower()) + r"\b", t) is not None


def arg_vals(args):
    out = []
    for v in (args or {}).values():
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(str(v))
        elif isinstance(v, str) and 2 <= len(v) <= 40:
            out.append(v)
    return out


S = collections.defaultdict(lambda: collections.defaultdict(list))


print("|---|" + "---|" * len(cols))
