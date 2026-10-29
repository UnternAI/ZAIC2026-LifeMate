from __future__ import annotations

from core_common import build_bundle, model_name
from backends import gold_rounds


def run(sample, env, catalog, ctx):
    b = build_bundle(sample, env, catalog, ctx)
    lab = sample["label"]
    for rnd in gold_rounds(lab["tool_calls"], lab["tool_results"]):
        if not b.start_round():
            break
        for c in rnd:
            b.gated_call(model_name(c["name"]), c.get("arguments") or {})
    return b.info(messages=b.messages())
