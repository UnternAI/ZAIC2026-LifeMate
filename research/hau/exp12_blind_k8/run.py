from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys


from . import checks


PKT = OUT/'packet'
K = 8
THINK_CAP = 1024

SUBSETS = ('text', 'asr')


def sample_key(key, i):
    return f'{key}__s{i}'


if __name__ == '__main__':
    main()
