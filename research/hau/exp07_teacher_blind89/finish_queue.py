from __future__ import annotations
import argparse
import fcntl
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import re


HERE = Path(__file__).resolve().parent

PINS = 'audits/completion_pins.json'
STATE = 'audits/completion_state.json'
SOURCE = 'audits/completion_source.py'
PARENT_FILES = 'audits/completion_parent_files.json'
CLAIM = 'audits/completion_claim.json'
ORIGINAL_STATE = 'audits/completion_original_run_state.json'
ORIGINAL_COUNT, EXTRA_COUNT, GLOBAL_CAP = 7, 82, 89
HALTED = {'halted_protocol', 'halted_uncertain'}


file_map, counter_for = c.file_map, c.counter_for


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
    return {**base,'completion':verify_files(files)}


if __name__ == '__main__': main()
