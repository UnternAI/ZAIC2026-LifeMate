from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

ACTION_OK = {'exact', 'fuzzy_ok'}


def load_rows(path):
    by_key = defaultdict(list)
    with open(path, encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                by_key[row['key']].append(row)
    return by_key


def classify(rows):

    kind = rows[0]['kind']
    right = [r for r in rows if r['class'] in ACTION_OK]
    if right:
        reasons = sorted({x for r in right for x in r['reasons'] if not x.startswith('multi_call')})
        return ('think_mask' if kind == 'stop' else 'resend'), '+'.join(reasons) or 'gate'
    classes = sorted({r['class'] for r in rows})
    if classes == ['optional_extra']:
        return 'hint_narrow', 'optional_extra'
    return 'hint_gold', '+'.join(classes)


def group_failed(by_key):

    out = []
    for key in sorted(by_key):
        rows = by_key[key]
        if any(r['keep'] for r in rows):
            continue
        group, detail = classify(rows)
        out.append({'key': key, 'kind': rows[0]['kind'], 'group': group, 'detail': detail, 'attempts': len(rows)})
    return out


def summarise(groups):
    return {'failed': len(groups),
            'by_group': dict(Counter(g['group'] for g in groups)),
            'by_group_kind': {f"{g}/{k}": n for (g, k), n in sorted(Counter((x['group'], x['kind']) for x in groups).items())},
            'by_detail': dict(Counter(f"{x['group']}/{x['kind']}/{x['detail']}" for x in groups).most_common())}


def write_jsonl(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


if __name__ == '__main__':
    main()
