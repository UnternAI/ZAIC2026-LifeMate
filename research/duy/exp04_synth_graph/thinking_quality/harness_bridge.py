from __future__ import annotations
import copy
import json
import os
import sys
import uuid
import hashlib
from pathlib import Path

def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


if __name__=='__main__':
    try:print(json.dumps({'ok':True,'value':run(json.load(sys.stdin))},ensure_ascii=False,default=str))
    except Exception as exc:
        import traceback
        traceback.print_exc(file=sys.stderr)
        print(json.dumps({'ok':False,'error':type(exc).__name__+':'+str(exc)[:400]},ensure_ascii=False))
