from __future__ import annotations
import argparse
from collections import defaultdict
import json
from pathlib import Path

from .phase1 import EXP09, OUT, _jsonl, _write_jsonl

OK = ('exact', 'fuzzy_ok')
GO_RATE, GO_GAP = 0.60, 0.15


def group_of(groups, reference):

    out = {}
    for g in groups:
        if reference.get(g['key'], {}).get('kind') == 'ask':
            out[g['key']] = 'ask'
        elif g['group'] == 'hint_narrow':
            out[g['key']] = 'optional_extra'
        elif g['detail'] in ('wrong_args', 'wrong_tool'):
            out[g['key']] = g['detail']
        else:
            out[g['key']] = 'other'
    return out


def _normalise(row):

    for choice in ((row.get('response') or {}).get('choices') or []):
        for call in (choice.get('message') or {}).get('tool_calls') or []:
            fn = call.get('function', {})
            if isinstance(fn.get('arguments'), dict):
                fn['arguments'] = json.dumps(fn['arguments'], ensure_ascii=False)
    return dict(row, attempt=row.get('attempt', 0))


def decide(with_prefix, baseline=None):
    reasons = []
    if with_prefix['all']['rate'] < GO_RATE:
        reasons.append(f"pass rate {with_prefix['all']['rate']} < {GO_RATE}")
    others = [v['rate'] for k, v in with_prefix.items() if k not in ('all', 'optional_extra') and v['n']]
    opt = with_prefix.get('optional_extra')
    if opt and others and max(others) - opt['rate'] > GO_GAP:
        reasons.append(f"optional_extra {opt['rate']} trails the best group by > {GO_GAP}")
    if baseline and with_prefix['all']['rate'] <= baseline['all']['rate']:
        reasons.append('thinking prefix does not beat the no-prefix baseline')
    return {'go': not reasons, 'reasons': reasons}


if __name__ == '__main__':
    main()
