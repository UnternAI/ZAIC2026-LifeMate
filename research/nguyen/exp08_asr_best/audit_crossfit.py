import argparse
import collections
import hashlib
import json
import random
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fingerprint(path):
    path = Path(path)
    if not path.is_file():
        return dict(path=str(path), status="missing")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(b)
    return dict(path=str(path), bytes=path.stat().st_size, sha256=h.hexdigest())


def jl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def id_hash(items):
    values = sorted(set(items))
    return dict(count=len(values), sha256_sorted_unique_utf8_lf=sha(("\n".join(values) + "\n").encode()))


def ids(path):
    return set(Path(path).read_text(encoding="utf-8").split())


if __name__ == '__main__':
    main()
