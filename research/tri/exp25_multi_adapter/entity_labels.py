from __future__ import annotations

import ast
import inspect
import re
import textwrap


def _singular(collection):
    if collection.endswith("ies"):
        return collection[:-3] + "y"
    return collection.removesuffix("s")


def replay_alternatives(row, source, runtime, data_root):

    calls = row["label"]["tool_calls"]
    alternatives = {}
    if _ORDER.search(" ".join([h["audio_text"] for h in row["history"] if h["role"] == "user"] + [row["audio_text"]])):
        return alternatives

    def replay(ordered):
        if source == "train":
            env = runtime["zaic_tools"].ToolEnv("train", row["id"], root=data_root)
        else:
            ctx = row["context"]
            apps = {app: {**spec, "state": row["_state"].get(app, {})} for app, spec in ctx["installed_apps"].items()}
            env = runtime["Simulator"]({"context": {**ctx, "installed_apps": apps}}, runtime["catalog"])
        results = [env.call(c["name"], c["arguments"]) for c in ordered]
        return runtime["state_hash"](env.get_state() if source == "train" else env.states), results

    reference = None
    for i, call in enumerate(calls):
        spec = runtime["tools"][call["name"]]
        if spec["kind"] != "write":
            continue
        for j in range(i + 1, len(calls)):
            other = calls[j]
            if other["name"] != call["name"]:
                break
            a, b = call["arguments"], other["arguments"]
            diffs = [k for k in a.keys() | b.keys() if a.get(k) != b.get(k) or (k in a) != (k in b)]
            if len(diffs) != 1:
                continue
            param = diffs[0]
            if not spec["parameters"]["properties"].get(param, {}).get("x-ref") or not isinstance(b.get(param), str):
                continue
            if reference is None:
                reference = replay(calls)
            gold_hash, gold_results = reference
            if gold_results != row["label"]["tool_results"] or any(
                not gold_results[k].get("ok") or gold_results[k].get("done") is False for k in (i, j)
            ):
                continue
            permuted = calls.copy()
            permuted[i], permuted[j] = permuted[j], permuted[i]
            new_hash, results = replay(permuted)
            results[i], results[j] = results[j], results[i]
            if new_hash == gold_hash and results == gold_results:
                alternatives.setdefault((i, param), set()).add(b[param])
    return alternatives
