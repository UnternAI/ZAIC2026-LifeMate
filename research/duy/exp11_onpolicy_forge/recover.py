from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

sys.path.append(str(REPO))
import re

import tri_run
from forge_render import LORA_TOK, load_tokenizer, make_row, render_target
from think_factory import checks as C
from think_factory import teacher as T
from think_factory.checks import TokenCounter, reasoning_issue
from think_factory.prompts import teacher_instruction
from think_factory.episode import POST_CALLS, POST_NOCALL
from think_factory.rethink import POST_CLOSE, arithmetic_issue, close_issue, unseen_ids
from common.env import load_catalog

O = REPO / "outputs" / "duy_exp11"
ASK = "sys.ask_missing_info"


def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def with_extra(api_msgs: list[dict], extra: str) -> list[dict]:

    if not extra or not api_msgs or api_msgs[0]["role"] != "system":
        return api_msgs
    return [{**api_msgs[0], "content": api_msgs[0]["content"] + "\n\n" + extra}] + api_msgs[1:]


def make_backend(src: Path, packets: dict, teacher, temperature, seed: int, receipts: dict, tok, workers: int,
                 extra: str = "", source: str = "rationale"):
    sys.path.insert(0, str(src))
    from lifemate.llm import _ChatTemplate

    names = {}

    class TeacherReplay(_ChatTemplate):
        def __init__(self):
            self.tok, self.thinking = tok, True


        def generate(self, prompts, episodes=None):
            outs = [None] * len(prompts)
            todo = []
            for i, (p, ep) in enumerate(zip(prompts, episodes)):
                pk, rnd = packets[ep.item["id"]], ep.rounds + 1
                if rnd <= pk["round"] and sha1(p) != pk["prompt_sha1"][rnd - 1]:
                    ep._forge_mismatch = rnd
                if rnd < pk["round"]:
                    outs[i] = pk["student_outputs"][rnd - 1]
                else:
                    todo.append(i)
            with cf.ThreadPoolExecutor(workers) as ex:
                for i, o in zip(todo, ex.map(lambda i: self.teacher_turn(episodes[i]), todo)):
                    outs[i] = o
            return outs

    return TeacherReplay()


if __name__ == "__main__":
    main()
