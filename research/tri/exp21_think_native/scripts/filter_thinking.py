import argparse
import json
import re
from collections import Counter
from pathlib import Path

SPLIT = re.compile(r"(?<=[.;])\s+")
USER = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)


def steps_of(row):
    return [t.split("</think>", 1)[0].strip() for t, l in row["segments"] if l]


if __name__ == "__main__":
    main()
