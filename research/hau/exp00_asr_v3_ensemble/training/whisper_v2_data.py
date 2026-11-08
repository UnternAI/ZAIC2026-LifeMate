from __future__ import annotations
import json, os, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ensemble'))
from data_policy import train_path

REPLAY_FRACTION = 0.30


if __name__ == '__main__':
    jobs, shared = plan()
    for j in jobs:
        n = len(j['base']); k = round(REPLAY_FRACTION / (1 - REPLAY_FRACTION) * n)
        print(j['group'], 'base', n, 'external/epoch', k, 'decode', len(j['decode']), 'synth_val', len(j['synth_val']))
    print('external pool', len(shared['external']))
