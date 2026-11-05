from __future__ import annotations

import argparse
import json
import os
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

from bp_run import is_scored, replay_to_break
from common.env import load_catalog as common_catalog
from common.scoring import fuzzy_keys, token_f1
from lifemate.agent import Agent, AgentConfig
from lifemate.data import import_tool_env, load_catalog, load_split
from lifemate.speech_verify import SPEECH_SPEC, SPEECH_TOOL


def values(v):
    if isinstance(v, list):
        return [x for e in v for x in values(e)]
    if isinstance(v, dict):
        return [x for e in v.values() for x in values(e)]
    return [] if isinstance(v, bool) or v is None else [v]


def present(v, text: str) -> bool:
    vs = values(v)
    return bool(vs) and all(fold(x) in fold(text) for x in vs)


def walk(o):
    if isinstance(o, dict):
        yield o
        for v in o.values():
            yield from walk(v)
    elif isinstance(o, list):
        for v in o:
            yield from walk(v)


def items_with(v, results, n=2):

    out = []
    for r in results:
        for d in walk(r):
            flat = {k: x for k, x in d.items() if not isinstance(x, (dict, list))}
            if any(str(x) == str(v) for x in flat.values()):
                out.append(json.dumps(flat, ensure_ascii=False)[:220])
                if len(out) >= n:
                    return out
    return out


if __name__ == "__main__":
    main()
