from __future__ import annotations
import argparse
from collections import Counter
from pathlib import Path
import subprocess


from .runner import load,guarded_path

HERE=Path(__file__).resolve().parent
ROOT=contract.ROOT


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--write',action='store_true');a=p.parse_args()
    m=prepare(a.out,a.write);print({k:m[k] for k in ('episodes','request_limit','behaviour','call_targets','terminal_targets')})
