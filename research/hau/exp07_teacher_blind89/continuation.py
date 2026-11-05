from __future__ import annotations
import argparse
import fcntl
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent

PINS = 'audits/continuation_pins.json'
STATE = 'audits/continuation_state.json'
SOURCE = 'audits/continuation_source.py'
PARENT_FILES = 'audits/continuation_parent_files.json'
CLAIM = 'audits/continuation_claim.json'
ORIGINAL_STATE = 'audits/continuation_original_run_state.json'
ORIGINAL_COUNT, EXTRA_COUNT, GLOBAL_CAP = 68, 21, 89
HALTED = {'halted_protocol', 'halted_uncertain'}


def length_only(response_raw, audited):

    try:
        value = strict_json(response_raw)
        choices = value['choices']
        if value['model'] != MODEL or not isinstance(choices, list) or len(choices) != 1:
            return False
        choice = choices[0]
        message = choice['message']
        if choice['finish_reason'] != 'length' or not isinstance(message, dict):
            return False
        if message.get('tool_calls') or message.get('function_call') or 'content' not in message:
            return False
        content = message['content']
        if content is not None and not isinstance(content, str):
            return False
        errors = set(audited['protocol_errors'])
        allowed = {'abnormal_finish', 'parse_or_schema:JSONDecodeError'}
        if content is None:
            allowed.add('parse_or_schema:TypeError')
        return (audited['status'] == 'failed' and 'abnormal_finish' in errors
            and errors <= allowed and (errors != {'abnormal_finish'} or audited.get('validation', {}).get('passed') is True))
    except (ValueError, KeyError, TypeError, IndexError):
        return False


def file_map(root):

    root = g.guarded_path(root).resolve()
    files = collect(root)
    for name in REPORTS:
        path = root/name
        if path.exists():
            files[name] = g.guarded_path(path).read_bytes()
    return files


def counter_for(manifest, counter):
    if counter is not None:
        return counter
    counter, metadata = contract.candidate_tokenizer()
    if metadata != manifest['tokenizer']:
        raise ValueError('Pinned tokenizer changed')
    return counter


@contextmanager
def claim_lock(parent):
    registry, lock = claim_paths(parent)
    with g.guarded_path(lock).open('a+b') as stream:
        try:
            fcntl.flock(stream,fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Continuation claim already locked') from None
        try: yield registry
        finally: fcntl.flock(stream,fcntl.LOCK_UN)


def verify_package(path, parent_zip=None):

    import zipfile
    base = base_verify(path)
    with zipfile.ZipFile(path) as archive:
        files = {name:archive.read(name) for name in archive.namelist()}
    pins = strict_json(files[PINS])
    parent_zip = g.guarded_path(parent_zip or pins['parent_zip'])
    if sha(parent_zip.read_bytes()) != pins['parent_zip_sha256']:
        raise ValueError('Original archive checksum differs from lineage')
    base_verify(parent_zip)
    with zipfile.ZipFile(parent_zip) as original:
        original_hashes = {name:sha(original.read(name)) for name in original.namelist()}
    if original_hashes != strict_json(files[PARENT_FILES]):
        raise ValueError('Original archive and inherited parent ledger differ')
    return {**base,'continuation':verify_files(files)}


if __name__ == '__main__': main()
