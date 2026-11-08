from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

from common.env import load_catalog, new_env
from forge_render import load_tokenizer, render_prompt
from roles import G3_MSG, call_key, empty_lookup, r1_merge, retry_args

O_IN = REPO / "outputs" / "duy_exp12"
O = REPO / "outputs" / "duy_exp14"

RESULT_LIMIT = 3000


def sha(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def pick(key: str, opts: list[str]) -> str:
    return opts[int(sha(key), 16) % len(opts)]


def split_target(row: dict) -> tuple[str | None, str]:

    segs = row["segments"]
    tr = [t for t, f in segs if f]
    if len(segs) == 3 and not segs[1][1]:
        return None, tr[0]
    think, sep, rest = tr[0].partition("\n</think>")
    return think, rest


def target_segments(prompt: str, row: dict, opening: str) -> list:
    think, rest = split_target(row)
    body = opening if not think else opening + "\n\n" + think
    return [[prompt, 0], [body + "\n</think>" + rest, 1]]


def misspell(s: str, key: str) -> str:

    rng = random.Random(key)
    letters = [i for i, ch in enumerate(s) if ch.isalpha()]
    if len(letters) < 4:
        return s + s[-1]
    i = rng.choice(letters[1:-1])
    return s[:i] + s[i + 1:] if rng.random() < 0.5 else s[:i] + s[i + 1] + s[i] + s[i + 2:]


def ids_in(obj) -> set:
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if (k == "id" or k.endswith("_id")) and isinstance(v, (str, int)):
                out.add(str(v))
            out |= ids_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= ids_in(v)
    return out


def name_of(obj, ident: str):
    if isinstance(obj, dict):
        if str(obj.get("id")) == ident:
            return obj.get("name") or obj.get("title") or ident
        for v in obj.values():
            r = name_of(v, ident)
            if r:
                return r
    elif isinstance(obj, list):
        for v in obj:
            r = name_of(v, ident)
            if r:
                return r
    return None


if __name__ == "__main__":
    main()
