from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
from tokenizers import Tokenizer

from . import phase2 as p2
from . import tool_names
from .official_client import OFFICIAL_MODEL, official_from_env
from .phase1 import EXP09, OUT, _jsonl, _write_jsonl, history_filler

PILOT2 = OUT/'pilot2'


def tokenizer():
    return Tokenizer.from_file(str(rr.TOKENIZER/'tokenizer.json'))


def verify(client, concurrency, tok):
    _, all_rows = summarise(tok)
    cell = PILOT2/'p2_gold'
    if p2.build_verify(cell, all_rows['p2_gold']):
        print('verify', json.dumps(p2.send_cell(cell/'verify', client, p2.EFFORTS['high'], concurrency)), flush=True)


if __name__ == '__main__':
    main()
