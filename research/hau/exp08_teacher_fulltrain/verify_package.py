from __future__ import annotations
import argparse
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path,PurePosixPath
import stat
import sys
import tempfile
import zipfile


def sha(data):return hashlib.sha256(data).hexdigest()
def canonical(value):return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def read(data):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out:raise ValueError('Duplicate JSON key')
            out[k]=v
        return out
    return json.loads(data,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite')))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('archive');a=p.parse_args();print(json.dumps(verify_package(a.archive),ensure_ascii=False,sort_keys=True))
