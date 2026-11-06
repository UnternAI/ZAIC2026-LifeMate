from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys


PKT = OUT/'packet'


def _with_instruction(text):
    return fn


def blind(client, concurrency):
    keys = rr.keys_of(PKT/'teacher_keys.txt')
    _setup(BLIND, keys, lambda body, ref: body)
    print('blind', json.dumps(_send(BLIND, client, keys, 0, None, concurrency)), flush=True)
    rr.check(BLIND, 'check')


def rationale(client, concurrency, tok):
    calls, stop_keys = failed_by_kind()
    for cell, keys, text, cap, is_stop in ((RAT, calls, pilot2.INSTRUCTION, p2.THINK_CAP, False),
                                            (STOP, stop_keys, stops.INSTRUCTION, stops.CAP, True)):
        if not keys:
            continue
        _setup(cell, keys, _with_instruction(text))
        print(cell.name, json.dumps(_send(cell, client, keys, 0, pilot2.EXTRA, concurrency)), flush=True)
        retry = sorted(k for k, r in gate(cell, tok, cap, is_stop).items() if not r['pass_pre_verify'])
        if retry:
            print(cell.name, 'retry', json.dumps(_send(cell, client, retry, 1, pilot2.EXTRA, concurrency)), flush=True)


if __name__ == '__main__':
    main()
