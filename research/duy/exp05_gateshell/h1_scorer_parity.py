from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict

import gs_common
import scorer2 as S2
from gs_common import OUTPUTS

import common.scoring as C
from common.env import load_catalog, load_samples

TOL = 1e-9
EXAMPLES = 25


def jcanon(x) -> str:
    return json.dumps(x, sort_keys=True, ensure_ascii=False)


def read_rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


if __name__ == "__main__":
    main()
