import json
import random
import re
import sys
from pathlib import Path

from asr_diff_analysis import BLOCK_RE, norm, segments


def rows(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        pr = "".join(t for t, f in r["segments"] if not f)
        co = "".join(t for t, f in r["segments"] if f)
        last = pr.rsplit("<|im_start|>user\n", 1)[-1]
        th, _, act = co.partition("</think>")
        key = (r["id"], pr.count("<|im_start|>assistant"), norm(last[:3000]), norm(act))
        out[key] = (last, th.strip(), act.strip())
    return out


if __name__ == "__main__":
    main()
