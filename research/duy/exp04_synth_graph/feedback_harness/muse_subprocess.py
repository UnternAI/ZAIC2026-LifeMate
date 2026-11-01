from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import uuid


def _sha(data):return hashlib.sha256(data).hexdigest()

def _json_bytes(value):
    return (json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n').encode()

class MuseSubprocess:
    def __init__(self,command,receipts_root,*,timeout=180):
        if not isinstance(command,(list,tuple))or not command or not all(isinstance(x,str)and x for x in command):
            raise ValueError('Muse command must be an argv list; shell strings are forbidden')
        if timeout<=0:raise ValueError('positive timeout required')
        self.command=list(command);self.root=Path(receipts_root);self.timeout=timeout
