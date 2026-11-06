from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import zipfile
from .run_rounds import OUT, PACKAGE, ROOT


SKIP_NAMES = {'run.lock'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--zip', type=Path); g.add_argument('--verify', type=Path)
    p.add_argument('--round', default='round0')
    a = p.parse_args()
    print(json.dumps(build(a.zip, OUT/a.round) if a.zip else verify(a.verify)))
