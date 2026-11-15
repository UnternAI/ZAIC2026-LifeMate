import argparse
import time
from pathlib import Path
from ..backfill.readers import backfill
from ..quality_ledger import Q


def main(line):
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path)
    parser.add_argument('--out-root',type=Path,default=Q)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--interval',type=float,default=30)
    args=parser.parse_args()
    while True:


        backfill(line,args.root,args.out_root)
        if not args.watch:return
        time.sleep(max(1,min(args.interval,60)))
