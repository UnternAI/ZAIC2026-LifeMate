from __future__ import annotations

import argparse
import json
from collections import defaultdict

import gs_common
from gs_common import holdout0_ids

import g3_0_phone_digits as g3
import gates_audit
from g3_0_incr_replay import FROZEN, MODULES


def corrupt(d: str, how: str) -> str:
    n = len(d)
    m = n // 2
    if how == "drop_last":
        return d[:-1]
    if how == "drop_mid":
        return d[:m] + d[m + 1:]
    if how == "dup_mid":
        return d[:m] + d[m] + d[m:]
    if how == "subst":
        return d[:n - 2] + str((int(d[n - 2]) + 1) % 10) + d[n - 1]
    if how == "swap":
        i = next((j for j in range(3, n - 1) if d[j] != d[j + 1]), 3)
        return d[:i] + d[i + 1] + d[i] + d[i + 2:]
    if how == "sep":
        return " ".join([d[:4], d[4:7], d[7:]])
    raise ValueError(how)


def build_rows(how: str):
    from common.env import load_catalog, load_samples
    from lifemate import ASK, catalog_tools

    samples, catalog = load_samples("train"), load_catalog("train")
    hold = set(holdout0_ids())
    rows, group = [], {}
    for s in samples:
        if s["id"] in hold:
            continue
        tools = {t.real: t for t in catalog_tools(s, catalog, None)}
        gold = s["label"]["tool_calls"]
        hit = None
        for j, c in enumerate(gold):
            t = tools.get(c["name"])
            if t is None or t.kind != "write" or c["name"] == ASK:
                continue
            ks = g3.phone_params(t, c.get("arguments") or {})
            if len(ks) == 1 and len(g3.digits_of(c["arguments"][ks[0]])) >= 9:
                hit = (j, ks[0])
                break
        if hit is None:
            continue
        j, k = hit
        pred = json.loads(json.dumps(gold))
        gold_val = gold[j]["arguments"][k]
        pred[j]["arguments"][k] = corrupt(g3.digits_of(gold_val), how)
        texts = [s["audio_text"]] + [t.get("audio_text") or "" for t in s.get("history") or [] if t.get("role") == "user"]
        nums = g3.spoken_numbers(texts)
        group[s["id"]] = "spoken" if nums == [gold_val] else "other"
        rows.append({"id": s["id"], "pred": pred, "gold": gold, "text": s["audio_text"]})
    return rows, group


if __name__ == "__main__":
    main()
