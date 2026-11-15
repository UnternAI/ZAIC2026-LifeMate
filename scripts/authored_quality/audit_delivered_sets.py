from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .quality_ledger import Q, QualityLedger, read_records, set_quality_md


INBOX = BATCH/'g4_coders/qledger/INBOX.md'
SETS = ('duy_g1_counter', 'duy_g1_mixed_b6')

PARAM = re.compile(r'<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>', re.S)


def sha(path):
    return hashlib.sha256(safe(path).read_bytes()).hexdigest()


def read(path):
    return [json.loads(s) for s in safe(path).read_text().splitlines() if s.strip()]


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)+'\n')


def tsv(path, rows, fields):
    with path.open('w') as f:
        w = csv.DictWriter(f, fieldnames=fields, delimiter='\t')
        w.writeheader()
        w.writerows(rows)


def parse_calls(text):
    return [(m.group(1), dict(PARAM.findall(m.group(2)))) for m in CALL.finditer(text)]


def same_argument(raw, expected):
    raw = raw.strip()
    if isinstance(expected, str):
        return raw == expected
    try:
        actual = json.loads(raw)
    except ValueError:
        try:
            actual = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return False
    return actual == expected


def write_visible_in_later_prompt(call, step, later_rows):

    for row in later_rows:
        prompt = row['segments'][0][0]
        current_turn = prompt.rsplit('</user_speech>', 1)[-1]
        calls = parse_calls(current_turn)
        if step >= len(calls):
            continue
        name, args = calls[step]
        if name == call['name'] and set(args) == set(call['arguments']) and all(
                same_argument(args[k], v) for k, v in call['arguments'].items()):
            return True
    return False


def draw_reason(records):
    if not records:
        return 'not found'
    if any(r.get('passed') is True for r in records):
        return 'other'
    codes = [str(c).lower() for r in records for c in r.get('reasons', [])]
    if any('selection' in c and 'mismatch' in c for c in codes):
        return 'selection mismatch'
    if any('too_long' in c or 'length' in c or '2048' in c for c in codes):
        return 'length'
    return 'no passing teacher draw'


class Audit:


    def gate(self, verdict, *, reason='', metrics=None, owner='set owner', refs=()):
        return {'verdict': verdict, 'reason': reason, 'metrics': metrics or {}, 'owner': owner,
                'command': 'python -m scripts.authored_quality.audit_delivered_sets',
                'evidence_refs': list(refs)}


if __name__ == '__main__':
    main()
