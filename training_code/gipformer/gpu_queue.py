from __future__ import annotations

import argparse
import csv
import ctypes
import fcntl
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


TOTAL_MIB = 16311


DECODE_CAP, TRAIN_CAP = 0.40, 0.65
DECODE_NEED, TRAIN_NEED = 6600, 10700


def gpu_stats():

    try:
        r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,temperature.gpu', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=20)
        if r.returncode:
            return None
        used, temp = r.stdout.strip().splitlines()[0].split(',')
        return int(used), int(float(temp))
    except (subprocess.SubprocessError, OSError, ValueError, IndexError):
        return None


def die_with_parent():

    ctypes.CDLL('libc.so.6', use_errno=True).prctl(1, signal.SIGTERM)


class Queue:

    def log(self, msg):
        print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


    def set(self, name, **kw):
        self.state['jobs'].setdefault(name, {}).update(kw)
        self.save()


    @staticmethod
    def kill(p):
        for sig, wait in ((signal.SIGTERM, 20), (signal.SIGKILL, 10)):
            try:
                os.killpg(p.pid, sig)
                p.wait(timeout=wait)
                return
            except ProcessLookupError:
                return
            except subprocess.TimeoutExpired:
                continue
