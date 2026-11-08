from __future__ import annotations
import argparse
from contextlib import contextmanager
import fcntl
import html
import json
from pathlib import Path
import zipfile


@contextmanager
def run_lock(root):
    with (root / 'run.lock').open('a+b') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('run is locked') from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def collect(root):

    files = {}
    def add(path):
        relative = path.relative_to(root).as_posix()
        safe_path(relative)
        if path.is_symlink():
            raise ValueError(f'symlink excluded: {relative}')
        if path.is_dir():
            for child in sorted(path.iterdir()):
                add(child)
        elif path.is_file():
            files[relative] = path.read_bytes()
        else:
            raise ValueError(f'non-regular file: {relative}')
    for name in sorted(ROOT_FILES - REPORTS):
        path = root / name
        if path.exists() or path.is_symlink():
            add(path)
    for name in sorted(DIRS):
        path = root / name
        if path.exists() or path.is_symlink():

            if path.is_symlink() or not path.is_dir():
                raise ValueError(f'unsafe evidence directory: {name}')
            for child in sorted(path.iterdir()):
                add(child)
    return files


def provider_reasoning(response):

    try:
        raw = read_json(response)
        message = raw['choices'][0]['message']
        fields = {k: message[k] for k in ('reasoning', 'reasoning_content', 'reasoning_details') if k in message}
    except (ValueError, KeyError, IndexError, TypeError):
        return {'availability': 'malformed', 'fields': {}}
    if not fields or all(v is None or v == '' for v in fields.values()):
        availability = 'missing'
    elif any(not isinstance(v, (str, list, dict)) for v in fields.values() if v is not None):
        availability = 'malformed'
    elif len({json.dumps(v, sort_keys=True) for v in fields.values() if v is not None}) > 1:
        availability = 'conflicting'
    else:
        availability = 'returned'
    return {'availability': availability, 'fields': fields}


def pretty(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--out')
    args = parser.parse_args()
    print(pretty(export_run(args.run, args.out)))


if __name__ == '__main__':
    main()
