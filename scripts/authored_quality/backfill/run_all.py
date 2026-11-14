import argparse
import json
from datetime import datetime
from pathlib import Path
from .readers import backfill
from ..quality_ledger import Q


INBOX=STATUS.with_name('INBOX.md')


def main():
    p=argparse.ArgumentParser();p.add_argument('--lines',nargs='+',default=LINES);p.add_argument('--out-root',type=Path,default=Q);a=p.parse_args()
    for line in a.lines:

        inbox=INBOX.read_text() if INBOX.exists() else ''
        import hashlib
        ledger,groups=backfill(line,out_root=a.out_root)
        g=groups['TOTAL']
        receipt={k:g[k] for k in ['planned','first_pass','sent_to_repair','rescued','rejected','unknown','unmapped','blocked_infra','unsent','lineage']}
        text=f'{datetime.now():%H:%M} {line} backfill -> '+json.dumps(receipt,sort_keys=True)+f'; ledger {ledger.path}; inbox_sha256={hashlib.sha256(inbox.encode()).hexdigest()}; stage passes are not whole-chain acceptance.\n'
        if a.out_root==Q:
            with STATUS.open('a') as f:f.write(text)
        print(text.strip(),flush=True)


if __name__=='__main__':main()
