from __future__ import annotations

import argparse
import ast
import collections
import datetime as dt
import hashlib
import json
import math
import operator
import random
import re
import statistics
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


ID_RE = re.compile(r'(?<![\w])(?:[A-Za-z][A-Za-z0-9]*[_-])+(?:[A-Za-z0-9]+)(?![\w])')
ISO = r'\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?)?'
DATE_RE = re.compile(ISO + r'|(?<!\d)\d{1,2}/\d{1,2}(?:/\d{2,4})?(?!\d)')
TIME_RE = re.compile(r'(?<![\w:])\d{1,2}:\d{2}(?::\d{2})?(?![\d:])')
NUMBER_RE = re.compile(r'(?<![\w])\d+(?:[.,]\d+)*(?![\w])')


NUM_ATOM = r'\d+(?:[.,]\d+)*'


def load(path):
    return json.loads(read_path(path).read_text(encoding='utf-8-sig'))


def jsonl(path):
    with read_path(path).open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def dump(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def js(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def sha(path):
    h = hashlib.sha256()
    with read_path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def leaves(obj, path=''):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f'{path}.{k}' if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from leaves(v, f'{path}[{i}]')
    elif obj is not None and not isinstance(obj, bool):
        yield path, obj


def normalize_num(s):
    s = str(s).strip()
    if re.fullmatch(r'\d{1,3}(?:[.,]\d{3})+', s):
        return str(int(s.replace('.', '').replace(',', '')))
    try:
        n = float(s.replace(',', '.'))
        return str(int(n)) if n.is_integer() else str(n)
    except ValueError:
        return s


def parse_json_content(m):
    c = m.get('content', '')
    if isinstance(c, dict):
        return c
    try:
        return json.loads(c)
    except (ValueError, TypeError):
        return None


def context(messages):

    spoken, results, request, current_time = [], [], '', None
    for m in messages:
        x = parse_json_content(m)
        if not isinstance(x, dict):
            if m.get('role') != 'system':
                spoken.append(str(m.get('content', '')))
            continue
        for k in ('request', 'context', 'history', 'LATEST_REQUEST'):
            if k in x:
                spoken.append(js(x[k]))
        request = x.get('LATEST_REQUEST', x.get('request', request))
        current_time = x.get('context', {}).get('current_time', current_time)
        results.extend(x.get('ACTUAL_CURRENT_RESULTS', []))
    unique = {js(x): x for x in results}
    return {'spoken': '\n'.join(spoken), 'results': list(unique.values()), 'request': request,
            'prefix': '\n'.join(str(m.get('content', '')) for m in messages), 'current_time': current_time}


def appears(v, text):
    if v['kind'] == 'enum':
        return bool(re.search(r'(?<!\w)' + re.escape(v['value']) + r'(?!\w)', text, re.I))
    return contained(v, text)


def candidate_ids(results, v):

    best = 0

    def visit(o):
        nonlocal best
        if isinstance(o, list):
            fields = collections.defaultdict(set)
            for item in o:
                if isinstance(item, dict):
                    for k, val in item.items():
                        if isinstance(val, str) and (k == 'id' or k.endswith('_id') or k.endswith('_code')):
                            fields[k].add(val)
                visit(item)
            for ids in fields.values():
                if v['value'] in ids:
                    best = max(best, len(ids))
        elif isinstance(o, dict):
            for val in o.values():
                visit(val)
    for ev in results:
        visit(ev.get('result', {}))
    return best


def copy_gate(reasoning, calls):
    remainder = reasoning
    for call in calls:
        remainder = remainder.replace(call.get('name', ''), ' ')
        for key, val in leaves(call.get('arguments', {})):
            for name in re.split(r'[.\[\]]+', key):
                if name:
                    remainder = re.sub(r'(?<!\w)' + re.escape(name) + r'(?!\w)', ' ', remainder)
            remainder = remainder.replace(str(val), ' ')
    remainder = re.sub(r'\b(?:calls|arguments|name|done|true|false|null)\b', ' ', remainder, flags=re.I)
    remaining = len(WORDS.findall(remainder))
    stripped = reasoning.strip()
    json_copy = stripped.startswith(('{', '[')) and ('"calls"' in stripped or '"arguments"' in stripped or '"name"' in stripped)
    assignments = re.findall(r'\b\w+\s*=\s*(?:"[^"]*"|\S+)', reasoning)
    assigned_chars = sum(len(s) for s in assignments)
    return remaining < 5 or json_copy or assigned_chars > len(reasoning) * .6, remaining


def native_calls(text):
    calls = []
    for m in re.finditer(r'<function=([^>]+)>(.*?)</function>', text, re.S):
        args = {}
        for p in re.finditer(r'<parameter=([^>]+)>\n?(.*?)\n?</parameter>', m[2], re.S):
            val = p[2].strip()
            try:
                val = json.loads(val)
            except ValueError:
                pass
            args[p[1]] = val
        calls.append({'name': m[1], 'arguments': args})
    return calls


def baseline_turns(rows, native=True):
    result = []
    for row in rows:
        if native:
            for i, (text, flag) in enumerate(row['segments']):
                if flag != 1 or '</think>' not in text:
                    continue
                reasoning, suffix = text.split('</think>', 1)
                reasoning = reasoning.removeprefix('<think>').strip()
                calls = native_calls(suffix)
                result.append({'id': row['id'], 'turn': i, 'reasoning': reasoning, 'calls': calls})
        else:
            for i, role in enumerate(row.get('trace', row).get('roles', [])):
                raw = role.get('raw', {})
                if isinstance(raw, str):
                    try:
                        raw = json.loads(raw)
                    except ValueError:
                        raw = {}
                result.append({'id': row['id'], 'turn': i, 'reasoning': raw.get('reasoning') or role.get('reasoning') or '',
                               'calls': (role.get('response') or {}).get('calls', [])})
    return result


def old_metrics(turns, tools, lengths):
    counts = collections.Counter(s for t in turns for s in map(normalized_sentence, sentences(t['reasoning'])) if s)
    total = sum(counts.values())
    wc = [len(WORDS.findall(t['reasoning'])) for t in turns]
    tc = [lengths[t['reasoning']] for t in turns] if lengths is not None else []
    write, eligible, covered = 0, 0, 0
    details = []
    for t in turns:
        cc = [c for c in t['calls'] if tools.get(c['name'], {}).get('kind') == 'write']
        if cc:
            write += 1
            vv = [v for c in cc for v in arg_values(c, tools) if v['kind'] != 'enum']
            all_hit = all(appears(v, t['reasoning']) for v in vv)
            if vv:
                eligible += 1
                covered += all_hit
            details.append({'id': t['id'], 'turn': t['turn'], 'values': len(vv), 'all_covered': all_hit})
    calc_turns = sum(bool(calculations(t['reasoning'])) for t in turns)
    return {'turns': len(turns), 'words_mean': statistics.mean(wc), 'words_median': statistics.median(wc),
            'tokens_mean': statistics.mean(tc) if tc else None, 'tokens_median': statistics.median(tc) if tc else None,
            'sentences': total, 'distinct_normalized_sentences': len(counts),
            'top10_coverage': sum(c for _, c in counts.most_common(10)) / max(1, total),
            'top30_coverage': sum(c for _, c in counts.most_common(30)) / max(1, total),
            'top30': counts.most_common(30), 'write_turns': write, 'write_turns_with_numeric_id_date': eligible,
            'write_all_values_covered': covered, 'write_all_values_covered_rate': covered / max(1, eligible),
            'write_vacuous_turns': write - eligible,
            'calculation_turns': calc_turns, 'calculation_rate': calc_turns / max(1, len(turns)),
            'write_details': details}


def observations(session):

    seen = {}
    for i, turn in enumerate(session['turns']):
        for event in context(turn['messages'])['results']:
            key = js(event)
            seen.setdefault(key, {'event': event, 'first_seen_turn': i})
    calls = [(i, c) for i, t in enumerate(session['turns']) if isinstance(t.get('target'), dict)
             for c in t['target'].get('calls', [])]
    result = list(seen.values())


    used = set()
    for o in sorted(result, key=lambda x: int(re.search(r'\d+', x['event'].get('source', '0')).group()) if re.search(r'\d+', x['event'].get('source', '0')) else 0):
        ev = o['event']
        candidates = [(j, i) for j, (i, c) in enumerate(calls) if j not in used and c == ev.get('call')]
        if candidates:
            before = [(j, i) for j, i in candidates if i < o['first_seen_turn']]
            j, i = (before or candidates)[0]
            used.add(j)
            o['producer_turn'] = i
            o['producer_call_index'] = j
        else:
            o['producer_turn'] = None
    return result


def behavior(target):
    if not isinstance(target, dict):
        return 'invalid'
    calls = target.get('calls') or []
    return 'ask' if any(c['name'] == 'sys.ask_missing_info' for c in calls) else 'act' if calls else 'done' if target.get('done') else 'empty'


def sentence_profile(rows):
    return collections.Counter(s for row in rows for s in set(map(normalized_sentence, sentences(row.get('reasoning', '')))) if s)


if __name__ == '__main__':
    main()
