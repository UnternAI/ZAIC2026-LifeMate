from __future__ import annotations
import re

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

def scalar_values(obj):
    if isinstance(obj, dict):
        for v in obj.values(): yield from scalar_values(v)
    elif isinstance(obj, list):
        for v in obj: yield from scalar_values(v)
    else: yield obj


def check_review(value):
    if (not isinstance(value, dict) or set(value) != {'verdict','reasons'}
            or value.get('verdict') not in {'pass','flag'} or not isinstance(value.get('reasons'), list)
            or any(not isinstance(r, str) for r in value['reasons'])):
        return {'verdict': 'flag', 'reasons': ['invalid_reviewer_schema']}
    if (value['verdict'] == 'pass' and value['reasons']) or (value['verdict'] == 'flag' and not value['reasons']):
        return {'verdict': 'flag', 'reasons': ['inconsistent_reviewer_verdict']}
    return value
