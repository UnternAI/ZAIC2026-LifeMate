from __future__ import annotations
import argparse
from collections import Counter
import html
import re
from pathlib import Path, PurePosixPath
import tempfile
import stat
import io
import zipfile
from . import glm_run as x, review
from .transport import encode, sha, strict_json, durable_write, write_json


def collect(root,*,reports=False):
    files={}
    def add(path):
        name=path.relative_to(root).as_posix(); safe(name)
        if path.is_symlink(): raise ValueError('Symlink excluded')
        if path.is_dir():
            for child in sorted(path.iterdir()): add(child)
        elif path.is_file(): files[name]=path.read_bytes()
        else: raise ValueError('Nonregular evidence')
    for name in sorted(ROOT_FILES | (REPORTS if reports else set())):
        if (root/name).exists(): add(root/name)
    for name in sorted(DIRS):
        if (root/name).exists(): add(root/name)
    return files


if __name__=='__main__': main()
