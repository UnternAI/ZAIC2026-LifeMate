from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from common.env import load_catalog as common_catalog
from common.scoring import fuzzy_keys, score_sample, token_f1
from lifemate.agent import Agent, AgentConfig
from lifemate.data import import_tool_env, load_catalog, load_split
from lifemate.lb_score import call_match_lb, score_sample_lb
from lifemate.llm import build_backend
from lifemate.prompt import dump_result
from lifemate.speech_verify import SPEECH_SPEC, SPEECH_TOOL, placebo_result
from lifemate.toolcall import parse_output

ASK = "sys.ask_missing_info"
BASE = "unsloth/Qwen3.5-4B"


class RecLLM:


    def __init__(self, llm):
        self.llm = llm

    def render(self, *a, **k):
        return self.llm.render(*a, **k)

    def count_tokens(self, text):
        return self.llm.count_tokens(text)

    def generate(self, prompts, episodes=None):
        outs = self.llm.generate(prompts, episodes)
        for ep, out in zip(episodes, outs):
            ep.raw = getattr(ep, "raw", []) + [out]
        return outs


def is_scored(name, cat):
    return name == ASK or cat.get(name, {}).get("kind") == "write"


def diff_kind(pred, gold, cat):

    props = (cat.get(gold["name"], {}).get("parameters") or {}).get("properties") or {}
    fz = fuzzy_keys(cat, gold["name"])
    pa = pred.get("arguments") or {}
    for k, gv in (gold.get("arguments") or {}).items():
        if k in fz:
            if k not in pa:
                return "thieu_tham_so"
            if token_f1(pa[k], gv) <= 0.6:
                return "chu_tu_do"
        elif k not in pa:
            return "thieu_tham_so"
        elif pa[k] != gv:
            s = props.get(k, {})
            if "x-ref" in s:
                return "id_xref"
            if s.get("type") in ("integer", "number"):
                return "so"
            if s.get("format") in ("date", "date-time", "time") or any(w in k for w in ("date", "time", "ngay", "gio")):
                return "ngay_gio"
            return s.get("type", "khac")
    return "khac"


def classify(pred, remaining, gold_scored, cat):

    if not gold_scored:
        return "lam_khi_gold_rong", None, None
    if not remaining:
        return "ghi_thua", None, None
    if pred["name"] == ASK:
        return "ask_thay_lam", remaining[0], None
    same = [g for g in remaining if g["name"] == pred["name"]]
    if same:
        return "sai_gia_tri", same[0], diff_kind(pred, same[0], cat)
    if any(g["name"] == ASK for g in remaining) and not any(g["name"] != ASK for g in remaining):
        return "lam_thay_ask", remaining[0], None
    return "sai_tool", remaining[0], None


if __name__ == "__main__":
    main()
