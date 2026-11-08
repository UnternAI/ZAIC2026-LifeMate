from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import html
import json
import math
import re
import zipfile
from pathlib import Path

from prepare import digest, file_hash, load, save, safe_run
from blind_generate import MODE, audit_result, row_key, verify
from evidence_index import canonical
from blind_contract import teacher_packet
from modal_deepseek import reasoning_metrics


def fence(text, language=''):
    mark = '`' * (max([len(x) for x in re.findall(r'`+', text)] + [2]) + 1)
    return '\n'.join((mark + language, text, mark))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    print(json.dumps(run(parser.parse_args().out), ensure_ascii=False))
