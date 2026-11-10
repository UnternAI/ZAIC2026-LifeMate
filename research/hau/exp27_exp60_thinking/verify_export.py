import argparse
from collections import defaultdict, Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import read, restore, dump


def lines(path, rows):
    path.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in rows))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out', type=Path); main(p.parse_args().out)
