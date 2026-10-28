from __future__ import annotations

import argparse
from collections import Counter

import gs_common
from gs_common import holdout0_ids

import g3_0_phone_digits as g3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", default="all", choices=["all", "holdout0", "nonholdout"])
    ap.add_argument("--show", action="store_true")
    a = ap.parse_args()

    from common.env import load_catalog, load_samples
    from lifemate import catalog_tools, ASK

    samples, catalog = load_samples("train"), load_catalog("train")
    hold = set(holdout0_ids())
    pick = {"all": lambda i: True, "holdout0": lambda i: i in hold, "nonholdout": lambda i: i not in hold}[a.ids]
    c = Counter()
    by_tool = Counter()
    shown = []
    for s in samples:
        if not pick(s["id"]):
            continue
        tools = {t.real: t for t in catalog_tools(s, catalog, None)}
        texts = [s["audio_text"]] + [t.get("audio_text") or "" for t in s.get("history") or [] if t.get("role") == "user"]
        nums = g3.spoken_numbers(texts)
        one = nums[0] if nums and len(nums) == 1 else None
        c["samples"] += 1
        c["samples_with_unique_number"] += one is not None
        c["samples_country_abstain"] += nums is None
        c["samples_multi_number"] += bool(nums) and len(nums) > 1
        gold_cands = []
        for call in s["label"]["tool_calls"]:
            t = tools.get(call["name"])
            if t is None or t.kind != "write" or call["name"] == ASK:
                continue
            ks = g3.phone_params(t, call.get("arguments") or {})
            if len(ks) == 1:
                gold_cands.append((call["name"], ks[0], call["arguments"][ks[0]]))
        for name, k, v in gold_cands:
            c["gold_phone_args"] += 1
            by_tool[f"{name}.{k}"] += 1
            if one is None:
                c["gold_phone_args_no_unique_spoken_number"] += 1
            elif v == one:
                c["gold_phone_args_equal_spoken"] += 1
            else:
                c["gold_phone_args_DIFFER_from_spoken"] += 1
                shown.append((s["id"], name, k, v, one, s["audio_text"]))
        if one is not None and not any(v == one for _, _, v in gold_cands):
            c["false_run_samples"] += 1
            shown.append((s["id"], "FALSE-RUN", "", [v for _, _, v in gold_cands], one, s["audio_text"]))
        if one is not None and any(v == one for _, _, v in gold_cands):
            req_runs = g3.digit_runs(s["audio_text"])
            word = any(r.digits == one and any(w in s["audio_text"].lower().split() for w in g3.DIGIT_WORDS) for r in req_runs)
            c["spoken_as_words" if word else "spoken_as_literal_or_history"] += 1
    print(f"ids={a.ids}")
    for k, v in c.items():
        print(f"  {k:48s} {v}")
    print("  by tool.param:", dict(by_tool))
    if a.show:
        for row in shown:
            print("  ", row)


if __name__ == "__main__":
    main()
