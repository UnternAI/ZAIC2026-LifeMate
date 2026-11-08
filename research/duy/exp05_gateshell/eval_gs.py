from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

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


def load_asr(paths: str, samples: list[dict]) -> dict[str, str]:

    asr = {Path(r["audio"]).name: r["text"] for p in paths.split(",") for r in map(json.loads, open(p, encoding="utf-8"))}
    need = [s["audio"] for s in samples] + [t["audio"] for s in samples for t in s.get("history") or []
                                            if t["role"] == "user"]
    missing = [x for x in need if Path(x).name not in asr]
    if missing:
        raise SystemExit(f"--asr: {len(missing)} of {len(need)} clips not in the cache, e.g. {missing[:3]}")
    print(f"ASR: {len(need)} clips ({len(samples)} requests) from {paths}")
    return asr


def with_asr(s: dict, asr: dict[str, str]) -> dict:

    hist = [dict(t, audio_text=asr[Path(t["audio"]).name]) if t["role"] == "user" else t for t in s.get("history") or []]
    return dict(s, request_text=asr[Path(s["audio"]).name], history=hist)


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
