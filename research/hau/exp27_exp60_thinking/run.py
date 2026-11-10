import argparse
import asyncio
from collections import Counter
import copy
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def read(path):
    return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


def restore(response, body):
    result = copy.deepcopy(response)
    mapping = {t['function']['name'].replace('.', '_'): t['function']['name'] for t in body['tools']}
    assert len(mapping) == len(body['tools'])
    pattern = re.compile(r'(?<![\w.])(' + '|'.join(map(re.escape, sorted(mapping, key=len, reverse=True))) + r')(?![\w])')
    def fix(s):
        return pattern.sub(lambda m: mapping[m[1]], s) if isinstance(s, str) else s
    for choice in (result or {}).get('choices', []):
        msg = choice.get('message') or {}
        for field in ('reasoning_content', 'reasoning', 'content'):
            if field in msg:
                msg[field] = fix(msg[field])
        for call in msg.get('tool_calls') or []:
            fn = call['function']
            fn['name'] = mapping.get(fn['name'], fn['name'])
            fn['arguments'] = fix(fn.get('arguments'))
    return result


def grade(checker, req, ref, response):
    reasoning, calls, content, rtok, err = checker.parse(response)
    tools = {t['function']['name']: t['function'] for t in req['body']['tools']}
    cls = 'no_response' if err == 'no_response' else checker.classify(ref, calls, tools)
    n = rtok if rtok is not None else round(len(reasoning) / 3.5)
    visible = json.dumps(req['body']['messages'], ensure_ascii=False) + json.dumps(req['body']['tools'], ensure_ascii=False)
    reasons = []
    if cls not in ('exact', 'fuzzy_ok'): reasons.append('action:' + cls)
    if err and err != 'no_response': reasons.append(err)
    if not reasoning.strip(): reasons.append('no_reasoning')
    if checker.PROTOCOL.search(reasoning): reasons.append('protocol_words')
    if checker.TOOL_MARKUP.search(content) and not calls: reasons.append('tool_call_as_text')
    if checker.CJK.search(reasoning): reasons.append('cjk')
    if any(t not in visible for t in checker.IDLIKE.findall(reasoning)): reasons.append('unseen_ids')
    if n > 4096: reasons.append('too_long')
    return {'match_gold': not reasons, 'match_mode': cls, 'reasons': reasons,
            'reasoning': reasoning.strip(), 'action': calls, 'think_tokens': n,
            'multi_call_info': len(calls) > 1}


def peak():
    now = dt.datetime.now(dt.timezone.utc)
    return now.weekday() < 5 and (1 <= now.hour < 4 or 6 <= now.hour < 10)


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--out', type=Path, required=True)
    p.add_argument('--cap', type=float, required=True); p.add_argument('--workers', type=int, default=32)
    p.add_argument('--relaxed', action='store_true')
    p.add_argument('--report-only', action='store_true'); asyncio.run(main(p.parse_args()))
