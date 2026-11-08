from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(HERE))
from harness6 import Ext, GatedEnvironment6, L
from backends import gold_rounds
from tau2.data_model.message import ToolCall
from common.env import load_catalog, load_samples, new_env
from common.scoring import evaluate


def patch(sample: dict, turns: list[str] | None) -> tuple[dict, str]:

    if turns is None:
        return sample, sample["audio_text"]
    s = copy.deepcopy(sample)
    for t, txt in zip([t for t in s.get("history") or [] if t.get("role") == "user"], turns[:-1]):
        t["audio_text"] = txt
    return s, turns[-1]


def replay(sample: dict, request_text: str, calls: list[dict], catalog: dict, ext: Ext, checks) -> tuple[object, list]:
    e1 = new_env("train", sample["id"])
    results = [e1.call(c["name"], c.get("arguments") or {}) for c in calls]
    env = new_env("train", sample["id"])
    genv = GatedEnvironment6(L.catalog_tools(sample, catalog, env), env, sample.get("history") or [], checks,
                             ext=ext, sample=sample, request_text=request_text)
    k = 0
    for rnd in gold_rounds(calls, results):
        if genv.stop_requested:
            break
        genv.sync_tools()
        for c in rnd:
            if genv.stop_requested:
                break
            genv.get_response(ToolCall(id=f"p{k}", name=L.model_name(c["name"]),
                                       arguments=copy.deepcopy(c.get("arguments") or {}), requestor="assistant"))
            k += 1
    return env, genv.events


if __name__ == "__main__":
    main()
