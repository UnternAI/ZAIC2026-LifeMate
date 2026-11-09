import argparse
import collections
import json
import random
import re
from pathlib import Path


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def kind_of(row):

    comp = row["segments"][-1][0]
    m = re.search(r"<function=([^>\n]+)>", comp)
    if m:
        return "ask" if m.group(1) == "sys.ask_missing_info" else "call"
    last_user = row["segments"][0][0].rsplit("<|im_start|>user\n", 1)[-1]
    return "stop" if last_user.startswith("<tool_response>") else "no_call"


if __name__ == "__main__":
    main()
