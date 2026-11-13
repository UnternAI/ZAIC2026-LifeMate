import collections
import json
import re
import sys
from pathlib import Path

from asr_diff_analysis import BLOCK_RE, MENTION, norm, segments


def rows(path):
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        pr = "".join(t for t, f in r["segments"] if not f)
        co = "".join(t for t, f in r["segments"] if f)
        last = pr.rsplit("<|im_start|>user\n", 1)[-1]
        th, _, act = co.partition("</think>")
        yield r["id"], last, th.strip(), act


if __name__ == "__main__":
    main()
