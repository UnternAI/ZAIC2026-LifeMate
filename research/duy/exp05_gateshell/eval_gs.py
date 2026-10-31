from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import gs_common
from gs_common import OUTPUTS, REPO, holdout0_ids, lao15_split

from common.env import load_catalog, load_samples, new_env
from common.scoring import evaluate
from common.seed import set_seed

import gs_registry
from backends import GoldBackend
from eval_holdout import pct
from fewshot import FewShotBank
from gs_episode import run_episode_gs
from lifemate import GatedEnvironment

AUDIT_MAX_PCT = 0.5


def resolve_ids(a, by_id: dict, lao: dict) -> list[str]:
    hold = holdout0_ids()
    if a.sets:
        ids = [i for w in a.sets.split(",") for i in lao[w]]
    elif a.ids == "holdout0":
        ids = hold
    elif a.ids == "all":
        ids = list(by_id)
    elif a.ids == "nonholdout":
        ids = [i for i in by_id if i not in set(hold)]
    else:
        ids = open(a.ids).read().split()
    return list(dict.fromkeys(ids))[: a.limit]


def gs_flags(a, ap_defaults: dict) -> dict:

    return {k: v for k, v in vars(a).items() if k in ap_defaults and v != ap_defaults[k]}


if __name__ == "__main__":
    main()
