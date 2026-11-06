from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import shutil

from . import pilot2
from . import regen
from . import stops
from .official_client import official_from_env
from .phase1 import OUT, _jsonl, _write_jsonl


def is_vietnamese(text):

    words = re.findall(r'\w+', QUOTED.sub(' ', text or ''))
    return bool(words) and sum(bool(VI.search(w)) for w in words) / len(words) > 0.3


def point(name):
    module, dir_attr, instr_attr, src, dst = TARGETS[name]
    setattr(module, dir_attr, dst)
    if not getattr(module, instr_attr).endswith(ENGLISH_ONLY):
        setattr(module, instr_attr, getattr(module, instr_attr) + ENGLISH_ONLY)
    return module, src, dst


if __name__ == '__main__':
    main()
