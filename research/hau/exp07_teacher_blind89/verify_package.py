from __future__ import annotations
import argparse
import hashlib
import json
import re
from pathlib import PurePosixPath
import stat
import zipfile
import zlib

EXPECTED_ROWS = 89
EXPECTED_REVIEWS = 178

DIRS = frozenset({'raw', 'first', 'recovery', 'source_snapshot', 'review_snapshots',
                  'audits', 'adjudications', 'tokenizer_snapshot', 'input_snapshot', 'baseline_snapshot'})
STATES = frozenset({'confirmed', 'failed', 'uncertain_delivery', 'orphan_response', 'not_run'})


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def read_json(data):
    def pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise ValueError(f'duplicate JSON key: {k}')
            out[k] = v
        return out
    return json.loads(data, object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def keyed(rows, name):
    if not isinstance(rows, list):
        raise ValueError(f'{name} must be a list')
    out = {}
    for row in rows:
        key = row.get('key')
        if not isinstance(key, str) or not key or '/' in key or '\\' in key or key in {'.', '..'} or key in out:
            raise ValueError(f'invalid/duplicate key in {name}')
        out[key] = row
    return out


def archive_token_counter(files, metadata):

    import importlib.metadata
    pins = metadata.get('files')
    if not isinstance(pins, dict) or not pins or 'tokenizer.json' not in pins:
        raise ValueError('missing archived tokenizer pins')
    for name, expected in pins.items():
        path = safe_path('tokenizer_snapshot/' + name)
        if path not in files or sha(files[path]) != expected:
            raise ValueError('archived tokenizer hash mismatch')
    if {n for n in files if n.startswith('tokenizer_snapshot/')} != {'tokenizer_snapshot/' + n for n in pins}:
        raise ValueError('extra archived tokenizer assets')
    libraries = metadata.get('libraries', {})
    if libraries != {'tokenizers': '0.23.3'} or importlib.metadata.version('tokenizers') != '0.23.3':
        raise ValueError('pinned tokenizers 0.23.3 required for verification')
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_str(files['tokenizer_snapshot/tokenizer.json'].decode())
    return lambda text: len(tokenizer.encode(text, add_special_tokens=False).ids)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive')
    args = parser.parse_args()
    print(json.dumps(verify_package(args.archive), sort_keys=True))


if __name__ == '__main__':
    main()
