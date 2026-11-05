from __future__ import annotations
import argparse
import copy
import hashlib
import json
import random
import re
from pathlib import Path


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read_json(path):
    return strict_json(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def resolve_pointer(root, pointer):

    if not isinstance(pointer, str) or not pointer.startswith('/') or pointer == '/':
        raise ValueError('invalid_reference')
    value = root
    for part in pointer[1:].split('/'):
        if re.search(r'~(?![01])', part):
            raise ValueError('invalid_reference')
        part = part.replace('~1', '/').replace('~0', '~')
        if isinstance(value, list):
            if not re.fullmatch(r'0|[1-9][0-9]*', part):
                raise ValueError('invalid_reference')
            value = value[int(part)]
        elif isinstance(value, dict):
            value = value[part]
        else:
            raise ValueError('invalid_reference')
    return copy.deepcopy(value)


def keyed(records, field=None):
    if isinstance(records, dict):
        return records
    result = {}
    for row in records:
        if row['key'] in result:
            raise ValueError('duplicate key')
        result[row['key']] = row[field] if field else row
    return result


if __name__ == '__main__': main()
