from __future__ import annotations

import argparse
import copy
import json
import sys

import gs_common
from gs_common import holdout0_ids

import tau2.agent.llm_agent as tau2_llm_agent
from common.env import load_catalog, load_samples, new_env
from tau2.data_model.message import AssistantMessage

import gs_agent
from backends import GoldBackend
from fewshot import FewShotBank
from gs_episode import run_episode_gs
from lifemate import run_episode
from tau2.utils.llm_utils import to_litellm_messages


class FakeLLM:


    def __init__(self, sample, mode):
        self.gold, self.calls = GoldBackend(sample, mode), []


class Recorder:
    def __init__(self, inner):
        self.inner, self.calls = inner, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="holdout0", help="holdout0 | all | id file")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--drivers", default="gold,llm")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    samples = load_samples("train")
    by_id = {s["id"]: s for s in samples}
    catalog = load_catalog("train")
    ids = holdout0_ids() if a.ids == "holdout0" else list(by_id) if a.ids == "all" else open(a.ids).read().split()
    ids = ids[: a.limit]


    bank = FewShotBank(samples, exclude_ids=set(holdout0_ids()))

    fake_slot = [None]
    fake = lambda *x, **k: fake_slot[0](*x, **k)
    tau2_llm_agent.generate = fake
    gs_agent.generate = fake

    bad = 0
    for cname in a.configs.split(","):
        kw = dict(CONFIGS[cname])
        if kw.get("fewshot_k"):
            kw["fewshot"] = bank
        for driver in a.drivers.split(","):
            diff, n_inputs = [], 0
            for i in ids:
                e02, e05 = run_both(by_id[i], catalog, kw, driver, fake_slot)
                n_inputs += len(e02["inputs"])
                for k in ("inputs", "info", "calls", "hash"):
                    if json.dumps(e02[k], ensure_ascii=False, sort_keys=True, default=str) != \
                            json.dumps(e05[k], ensure_ascii=False, sort_keys=True, default=str):
                        diff.append((i, k))
            bad += len(diff)
            print(f"{cname:18s} {driver:4s} samples={len(ids)} model_inputs={n_inputs} diffs={len(diff)} "
                  f"{diff[:5] if diff else ''}", flush=True)
    print("parity", "OK" if not bad else f"FAILED ({bad} diffs)")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
