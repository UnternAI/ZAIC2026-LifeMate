from __future__ import annotations
import json
import re
import unicodedata


TOKEN = re.compile(r'\b[a-z]{1,8}_\d{1,6}\b|\b\d{1,2}:\d{2}\b|\b\d{3,}\b|"[^"]{2,60}"')


ISO_TIME = re.compile(r"^\d{4}-\d{2}-\d{2}T(\d{2}):(\d{2})")


def _norm(text):
    return unicodedata.normalize('NFC', text or '').casefold()


def _sentences(text):
    return re.split(r'(?<=[.!?])\s+|\n+', text or '')


def unsupported_claim(reasoning, messages):

    context = _norm(json.dumps(messages, ensure_ascii=False))
    has_tool_result = any(m.get('role') == 'tool' for m in messages)
    for sentence in _sentences(reasoning):
        if not CLAIM.search(sentence):
            continue
        if LOOKUP.search(sentence) and not has_tool_result:
            return 'claim_without_any_tool_result'
        for token in TOKEN.findall(sentence):
            if _norm(token.strip('"')) not in context:
                return f'claim_cites_unseen:{token[:30]}'
    return None


def stop_not_itemised(reasoning):
    words = re.findall(r'\w+', reasoning or '')
    if len(words) < 8 or not DONE_VERB.search(reasoning or ''):
        return 'stop_not_itemised'
    return None


def needs_arithmetic(gold, messages, tools):

    if 'name' not in gold:
        return False
    context = _norm(json.dumps(messages, ensure_ascii=False))
    fuzzy = provenance.fuzzy_args(tools, gold['name'])
    for path, value in provenance.leaves(gold.get('arguments') or {}):
        if path.split('.')[0].split('[')[0] in fuzzy:
            continue
        if isinstance(value, str) and (m := ISO_TIME.match(value)):
            if f'{m.group(1)}:{m.group(2)}' not in context and f'{int(m.group(1))}:{m.group(2)}' not in context:
                return True
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 10:
            if not any(_norm(f) in context for f in provenance.number_forms(value)):
                return True
    return False


def missing_arithmetic(reasoning, gold, messages, tools):
    if needs_arithmetic(gold, messages, tools) and not ARITH.search(reasoning or ''):
        return 'computed_value_without_arithmetic'
    return None
