from __future__ import annotations

import argparse
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from analyze_think_gain import behaviour, first_error
from make_failures_html import call_str

E = html.escape
USER_RE = re.compile(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", re.S)
OK = 0.999


def boot(d: np.ndarray) -> list[float]:
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    return [round(100 * float(np.percentile(bs, 2.5)), 2), round(100 * float(np.percentile(bs, 97.5)), 2)]


if __name__ == "__main__":
    main()
