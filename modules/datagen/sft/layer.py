from __future__ import annotations

import collections
import json
import re
from pathlib import Path

import modules.datagen.checks.thinking.fidelity as F
import modules.datagen.checks.thinking.temporal as T
from modules.datagen.checks.thinking.hint_leak import check_hint_leak
from modules.datagen.sft.build import jl
from modules.datagen.sft.build import lam_copy
from modules.datagen.sft.build import prompt_key
from modules.datagen.sft.rows import action_call
from modules.datagen.sft.rows import source_of
from modules.datagen.sft.rows import split
from modules.datagen.sft.rows import step_of
from modules.datagen.sft.rows import tool_specs

KEY_RE = re.compile(r"^(?P<id>.+?)_(?P<inp>text|asr|r3)_(?P<step>\d+)$")


def _norm_args(args: dict) -> str:
    return json.dumps(
        {
            k: v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            for k, v in args.items()
        },
        ensure_ascii=False,
        sort_keys=True,
    )


def base_index(base_rows: list[dict]) -> tuple[dict, dict]:

    by_step, by_prompt = {}, {}
    for r in base_rows:
        sp = split(r)
        if sp is None:
            continue
        prompt, _, action = sp
        by_prompt.setdefault(prompt_key(prompt), r)
        call = action_call(action, tool_specs(prompt))
        if call:
            k = (
                source_of(r, prompt),
                r["id"],
                step_of(prompt),
                call[0],
                _norm_args(call[1]),
            )


            if k not in by_step or (
                lam_copy(by_step[k]) is None and lam_copy(r) is not None
            ):
                by_step[k] = r
    return by_step, by_prompt


def with_fuzzy_strings(action: str, sent: dict, gold: dict) -> str:

    for k, v in sent.items():
        if v != gold.get(k):
            pat = re.compile(
                rf"(<parameter={re.escape(k)}>\n?)(.*?)(\n?</parameter>)", re.S
            )
            action = pat.sub(
                lambda m: m.group(1) + str(v) + m.group(3), action, count=1
            )
    return action


MAX_THINKING_CHARS = int(1024 * 3.5)


def teacher_label(a: dict) -> str:

    t = a.get("teacher") or {}
    if not isinstance(t, dict):
        return str(t)
    run = f"/{t['run']}" if t.get("run") else ""
    return f"{t.get('model_returned') or t.get('model_requested') or 'unknown'}/{t.get('hint_version') or '?'}{run}"


def teacher_rank(a: dict) -> int:

    return 1 if "qwen" in teacher_label(a).lower() else 0


def strip_hint(system: str, hints: list[str]) -> str:
    for h in sorted(hints, key=len, reverse=True):
        if system.endswith(h):
            return system[: -len(h)]
    return system


def _calls_of(attempt: dict) -> list[dict]:

    out = []
    for c in attempt.get("action") or []:
        if "function" in c:
            fn = c["function"]
            args = fn.get("arguments")
            out.append(
                {
                    "function": {
                        "name": fn.get("name", ""),
                        "arguments": args
                        if isinstance(args, str)
                        else json.dumps(args or {}, ensure_ascii=False),
                    }
                }
            )
        else:
            out.append(
                {
                    "function": {
                        "name": c.get("name", ""),
                        "arguments": json.dumps(
                            c.get("arguments") or {}, ensure_ascii=False
                        ),
                    }
                }
            )
    return out


def _answer_of(attempt: dict) -> str:
    msg = ((attempt.get("response") or {}).get("choices") or [{}])[0].get(
        "message"
    ) or {}
    return (msg.get("content") or "").strip()


def shortest_first(passing: list[tuple]) -> list[tuple]:

    return sorted(passing, key=lambda p: len(p[1]))
