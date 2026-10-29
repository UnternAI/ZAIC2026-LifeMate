from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from common.env import load_catalog, load_samples, new_env
from common.scoring import evaluate
from common.seed import set_seed

from fewshot import FewShotBank
from lifemate import GatedEnvironment, run_episode
from router import Router


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p / 100))] if xs else None


if __name__ == "__main__":
    main()
