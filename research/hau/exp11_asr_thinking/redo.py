from __future__ import annotations
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys


from . import run


KEYS = EXP11/'tri_verify/redo111_keys.txt'
PACKET = EXP11/'packet'
NAME = 'thinking_asr_redo111'
CANNOT = 'CANNOT_INFER'


def generate(client, concurrency, tok):
    point()
    calls, stop_keys = split(rr.keys_of(KEYS))
    for cell, keys, text, cap, is_stop in ((run.RAT, calls, pilot2.INSTRUCTION + ENGLISH_ONLY + FINAL_VALUES, p2.THINK_CAP, False),
                                            (run.STOP, stop_keys, stops.INSTRUCTION + ENGLISH_ONLY, stops.CAP, True)):
        if not keys:
            continue
        run._setup(cell, keys, run._with_instruction(text))
        print(cell.name, json.dumps(run._send(cell, client, keys, 0, pilot2.EXTRA, concurrency)), flush=True)
        retry = sorted(k for k, r in judged(cell, tok, cap, is_stop).items()
                       if not r['pass_pre_verify'] and r['why'] not in ('cannot_infer', 'provenance'))
        if retry:
            print(cell.name, 'retry', json.dumps(run._send(cell, client, retry, 1, pilot2.EXTRA, concurrency)), flush=True)


JUDGE = OUT/'judge'


def _transcript(body):
    lines = []
    for m in body['messages']:
        if m['role'] == 'system':

            lines.append(f"SYSTEM CONTEXT (rules, installed apps, current date, user profile):\n{m['content']}")
            continue
        if m.get('tool_calls'):
            lines += [f"ASSISTANT CALL: {c['function']['name']} {c['function'].get('arguments')}" for c in m['tool_calls']]
        elif m.get('content'):
            lines.append(f"{m['role'].upper()}: {m['content']}")
    return '\n'.join(lines)


def configure(base, packet, keys, name):
    global OUT, PACKET, KEYS, NAME, JUDGE
    OUT, PACKET, KEYS, NAME = Path(base).resolve(), Path(packet).resolve(), Path(keys).resolve(), name
    JUDGE = OUT/'judge'


def rescue(client, concurrency, tok):

    global KEYS
    point()
    run.blind(client, concurrency)
    failed = sorted(k for k in rr.keys_of(PACKET/'teacher_keys.txt') if k not in run.blind_kept())
    (OUT/'rationale_keys.txt').write_text(''.join(k + '\n' for k in failed))
    KEYS = OUT/'rationale_keys.txt'
    if failed:
        generate(client, concurrency, tok)
        finalize(tok)
        judge(client, concurrency)
        apply_judge()


if __name__ == '__main__':
    main()
