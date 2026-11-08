from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import unicodedata
from .phase1 import OUT, _jsonl

ID = re.compile(r'^[a-z]{1,8}_\d{1,6}$')


def norm(text):
    return unicodedata.normalize('NFC', str(text)).casefold()


def leaves(value, path=''):
    if isinstance(value, dict):
        for k, v in value.items():
            yield from leaves(v, f'{path}.{k}' if path else k)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            yield from leaves(v, f'{path}[{i}]')
    else:
        yield path, value


ISO = re.compile(r'^(\d{4}-\d{2}-\d{2})T(\d{2}):(\d{2}):\d{2}')


def mention_forms(value):

    forms = set(number_forms(value))
    if isinstance(value, str) and (m := ISO.match(value)):
        hh, mm = m.group(2), m.group(3)
        forms |= {f'{hh}:{mm}', f'{int(hh)}:{mm}', f'{int(hh)}h{mm}', f'{hh}h{mm}'}
    if isinstance(value, (int, float)) and not isinstance(value, bool) and float(value).is_integer() and value >= 1000:
        n = int(value)
        if n % 100_000 == 0:
            m_ = f'{n / 1_000_000:g}'
            forms |= {f'{m_} million', f'{m_} triệu', f'{m_}m', f'{m_.replace(".", ",")} triệu'}
        if n % 1000 == 0:
            k = n // 1000
            forms |= {f'{k}k', f'{k} nghìn', f'{k} ngàn', f'{k},000', f'{k}.000'}
    return sorted(forms)


def number_forms(value):

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return [str(value)]
    forms = {str(value)}
    if float(value).is_integer():
        n = int(value)
        forms |= {str(n), f'{n:,}', f'{n:,}'.replace(',', '.'), f'{float(n)}'}
    return sorted(forms)


def fuzzy_args(tools, name):
    for t in tools:
        fn = t.get('function', t)
        if fn.get('name') == name:
            return {k for k, v in fn.get('parameters', {}).get('properties', {}).items() if v.get('x-match') == 'fuzzy'}
    return set()


def check(row):

    gold = row['gold']
    if 'name' not in gold:
        return {'status': 'pass', 'values': []}
    context = norm(json.dumps(row['messages'], ensure_ascii=False) + json.dumps(row['tools'], ensure_ascii=False))
    thinking = norm(row['thinking'])
    fuzzy = fuzzy_args(row['tools'], gold['name'])
    values = []
    for path, value in leaves(gold.get('arguments') or {}):
        if path.split('.')[0].split('[')[0] in fuzzy:
            continue
        in_context = any(norm(f) in context for f in number_forms(value))
        mentioned = any(norm(f) in thinking for f in mention_forms(value))
        if in_context:
            cls = 'sourced'
        elif mentioned and not (isinstance(value, str) and ID.match(value)):
            cls = 'derived_explained'
        else:
            cls = 'unsourced'
        values.append({'path': path, 'value': value, 'class': cls, 'mentioned': mentioned})
    return {'status': 'fail' if any(v['class'] == 'unsourced' for v in values) else 'pass', 'values': values}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--package', type=Path, default=OUT/'full/student_verify.jsonl')
    a = p.parse_args()
    rows = _jsonl(a.package)
    results = {r['key']: check(r) for r in rows}
    vals = [v for res in results.values() for v in res['values']]
    report = {'rows': len(rows), 'fail': sum(r['status'] == 'fail' for r in results.values()),
              'values': len(vals), 'by_class': dict(Counter(v['class'] for v in vals)),
              'sourced_not_mentioned': sum(v['class'] == 'sourced' and not v['mentioned'] for v in vals),
              'failed': {k: [v for v in r['values'] if v['class'] == 'unsourced'] for k, r in results.items() if r['status'] == 'fail'}}
    (a.package.parent/'provenance_report.json').write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != 'failed'}, indent=1))
    for key, bad in list(report['failed'].items())[:12]:
        print(key, [(b['path'], b['value']) for b in bad])


if __name__ == '__main__':
    main()
