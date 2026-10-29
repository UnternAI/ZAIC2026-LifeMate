from __future__ import annotations

import argparse
import importlib
import json
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import core_common as cc
from core_common import FewShotBank, LLMConfig, RunCtx

from common.env import load_catalog, load_samples, new_env, zaic_tools
from common.scoring import evaluate
from common.seed import set_seed

GOLD_CORES = {"gold", "gold_tau2"}


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * p / 100))] if xs else None


class Router:


    def __init__(self, urls, mode, slot):
        self.urls, self.mode, self.slot = urls, mode, slot
        self.busy, self.lock = Counter(), threading.Lock()

    def acquire(self, sample_id):
        with self.lock:
            u = (min(self.urls, key=lambda x: self.busy[x]) if self.mode == "least"
                 else self.urls[self.slot[sample_id] % len(self.urls)])
            self.busy[u] += 1
            return u

    def release(self, url):
        with self.lock:
            self.busy[url] -= 1


if __name__ == "__main__":
    main()
