from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys


PKT = OUT/'packet'
RAT_EN, STOP_EN = OUT/'rationale_en', OUT/'stops_en'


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


def english_redo(client, concurrency, tok):

    for cell, src, text, cap, is_stop in ((RAT_EN, RAT, pilot2.INSTRUCTION, p2.THINK_CAP, False),
                                          (STOP_EN, STOP, stops.INSTRUCTION, stops.CAP, True)):
        keys = sorted(k for k, r in gate(src, tok, cap, is_stop).items() if r['pass_pre_verify'] and is_vietnamese(r['reasoning']))
        if not keys:
            continue
        _setup(cell, keys, _with_instruction(text + ENGLISH_ONLY))
        print(cell.name, len(keys), json.dumps(_send(cell, client, keys, 0, pilot2.EXTRA, concurrency)), flush=True)
        retry = sorted(k for k, r in gate(cell, tok, cap, is_stop).items() if not r['pass_pre_verify'] or is_vietnamese(r['reasoning']))
        if retry:
            print(cell.name, 'retry', json.dumps(_send(cell, client, retry, 1, pilot2.EXTRA, concurrency)), flush=True)


if __name__ == '__main__':
    main()
