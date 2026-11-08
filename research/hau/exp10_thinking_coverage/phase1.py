from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

from .official_client import OFFICIAL_MODEL, OfficialClient, official_from_env
from . import tool_names


EXP09 = rr.OUT/'round0'

PARITY = OUT/'parity'

MODAL_EXACT_EXP07 = (67, 89)


def _jsonl(path):
    with open(path, encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def modal_keys():

    rows = json.loads((EXP09/'attempts/a0/attempts.json').read_text())['rows']
    return sorted(k for k, v in rows.items() if v['status'] == 'confirmed')


def _summary(rows):

    return {'n': len(rows), 'class': dict(Counter(r['class'] for r in rows)),
            'action_ok': sum(r['class'] in ('exact', 'fuzzy_ok') for r in rows),
            'kept': sum(r['keep'] for r in rows),
            'no_reasoning': sum('no_reasoning' in r['reasons'] for r in rows),
            'think_tokens_p50': sorted(r['think_tokens'] for r in rows)[len(rows) // 2] if rows else None}


def history_filler():

    report = json.loads((OUT/'probe/report.json').read_text())
    if 'history_reasoning' not in report.get('normal', {}):
        raise SystemExit('Run probe first: no accepted history reasoning filler')
    return report['normal']['history_reasoning']


if __name__ == '__main__':
    main()
