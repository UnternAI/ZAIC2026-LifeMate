from __future__ import annotations
import copy
import hashlib
import importlib.util
import json
import os
import re
import tempfile
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def strict_json(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    return json.loads(text, object_pairs_hook=pairs,
                      parse_constant=lambda _: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))


def load(path):
    return strict_json(Path(path).read_text())


CONTROL = re.compile(r'<\|[^>]*\|>|</?(?:think|tool_call|tool_response|function|parameter)(?:[=>\s])')


def resolve_pointer(root, pointer):
    if not isinstance(pointer, str) or not pointer.startswith('/') or pointer == '/':
        raise ValueError('Evidence must be a non-root JSON pointer into visible_input')
    obj = root
    for part in pointer[1:].split('/'):
        if re.search(r'~(?![01])', part):
            raise ValueError('Invalid JSON pointer escape')
        part = part.replace('~1', '/').replace('~0', '~')
        if isinstance(obj, list):
            if not re.fullmatch(r'0|[1-9]\d*', part): raise ValueError('Invalid list index')
            obj = obj[int(part)]
        elif isinstance(obj, dict): obj = obj[part]
        else: raise ValueError('Cannot descend into scalar')
    return obj

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def verify_index(packet):
    if packet['evidence_index'] != build_index(packet['visible_input']):
        raise ValueError('Evidence index does not match visible packet')
    for entry in packet['evidence_index']['entries']:
        resolve_pointer(packet['visible_input'], entry['pointer'])
    return {entry['id']: entry for entry in packet['evidence_index']['entries']}


def teacher_packet(row):
    visible = row['visible_input']
    if not isinstance(visible, dict) or set(visible) != VISIBLE:
        raise ValueError('Unexpected visible fields')
    if not isinstance(visible['request'], str) or not isinstance(visible['context'], dict):
        raise ValueError('Invalid request/context')
    if set(visible['context']) - CONTEXT:
        raise ValueError('Unknown context field')
    if not isinstance(visible['history'], list) or not isinstance(visible['observations'], list):
        raise ValueError('Invalid prefix lists')
    for turn in visible['history']:
        if not isinstance(turn, dict) or set(turn) - HISTORY:
            raise ValueError('Unknown history field')
    for observation in visible['observations']:
        if not isinstance(observation, dict) or set(observation) != {'call', 'result'}:
            raise ValueError('Unknown observation field')
        call = observation['call']
        if not isinstance(call, dict) or set(call) != {'name', 'arguments'}:
            raise ValueError('Invalid prior call')
    catalog = visible['catalog']
    if not isinstance(catalog, dict) or set(catalog) != {'apps'} or not isinstance(catalog['apps'], list):
        raise ValueError('Unknown catalog envelope')
    for app in catalog['apps']:
        if not isinstance(app, dict) or set(app) - {'id', 'name_vi', 'group', 'description', 'tools'}:
            raise ValueError('Unknown app envelope')
        for tool in app['tools']:
            if not isinstance(tool, dict) or set(tool) - {'name', 'app', 'kind', 'description', 'parameters', 'returns'}:
                raise ValueError('Unknown tool envelope')


    canonical(visible)
    visible = copy.deepcopy(visible)
    return {'visible_input': visible, 'evidence_index': build_index(visible)}

def _object(props):
    return {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}


def typed_equal(a, b):
    if type(a) is not type(b): return False
    if isinstance(a, dict): return a.keys() == b.keys() and all(typed_equal(a[k], b[k]) for k in a)
    if isinstance(a, list): return len(a) == len(b) and all(typed_equal(x, y) for x, y in zip(a, b))
    return a == b

def decision_shape(decision):
    return (isinstance(decision, dict) and set(decision) == {'kind', 'name', 'arguments'}
            and decision.get('kind') in ('call', 'stop') and isinstance(decision.get('arguments'), dict)
            and ((decision['kind'] == 'call' and isinstance(decision['name'], str))
                 or (decision['kind'] == 'stop' and decision['name'] is None and decision['arguments'] == {})))
