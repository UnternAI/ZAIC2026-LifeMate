from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import random
import re

from . import tool_names
from .official_client import OFFICIAL_MODEL, official_from_env
from .phase1 import EXP09, OUT, _jsonl, _write_jsonl, history_filler

PILOT = OUT/'pilot'

THINK_CAP = 512


def _key_set(path):
    return {r['key'] for r in _jsonl(path)} if Path(path).exists() else set()


def select(groups, reference, ambiguous, seed=SEED):

    rng, plan = random.Random(seed), {}
    for arm, n in ARMS.items():
        pool = sorted(g['key'] for g in groups if g['group'] == arm and g['key'] not in ambiguous)
        if arm == 'hint_gold':
            asks = [k for k in pool if reference[k]['kind'] == 'ask']
            rest = [k for k in pool if reference[k]['kind'] != 'ask' and reference[k]['kind'] == 'call']
            picked = asks[:n] + rng.sample(rest, max(0, n - len(asks)))
        else:
            picked = rng.sample(pool, min(n, len(pool)))
        rng.shuffle(picked)
        half = len(picked) // 2
        plan[arm] = {'default': sorted(picked[:half]), 'high': sorted(picked[half:])}
    return plan


def _append_system(body, text):
    out = json.loads(json.dumps(body))
    if out['messages'][0]['role'] != 'system':
        raise ValueError('Expected the system prompt first')
    out['messages'][0]['content'] += text
    return out


def hinted_body(arm, body, ref):
    if arm == 'resend':
        return body
    if arm == 'hint_narrow':
        return _append_system(body, NARROW_RULE)
    return _append_system(body, GOLD_HINT.format(action=_gold_text(ref['gold'])))


def leaks(thinking, gold):

    found = []
    if LEAK.search(thinking or ''):
        found.append('leak_words')
    args = gold.get('arguments') or {}
    if args and json.dumps(args, ensure_ascii=False) in (thinking or ''):
        found.append('verbatim_gold_args')
    return found


if __name__ == '__main__':
    main()
