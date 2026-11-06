from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys


ROOT = contract.ROOT


MAX_ATTEMPT = 5
RESAMPLE_TEMPERATURE = 0.7


def _sha_crlf(path):

    return hashlib.sha256(Path(path).read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')).hexdigest()


def keys_of(path):
    return [line.strip() for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]


if __name__ == '__main__':
    main()
