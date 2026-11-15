import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


def tree_hash(root,patterns):
    root=Path(root);files=sorted({f for pattern in patterns for f in root.glob(pattern) if f.is_file() and '__pycache__' not in f.parts})
    h=hashlib.sha256()
    for f in files:h.update(f.relative_to(root).as_posix().encode()+b'\0'+f.read_bytes()+b'\0')
    return h.hexdigest()


def snapshot(repo):
    pkg=Path(repo)/'modules/datagen'
    return {'tree':str(Path(repo).resolve()),'code_hash':tree_hash(pkg,['**/*.py','agents/**/*.md','agents/**/*.yaml','agents/**/*.yml','agents/**/*.json']),'gate_code_hash':tree_hash(pkg,['checks/**/*.py']),'at':datetime.now(timezone.utc).isoformat()}


def verify(repo,receipt):
    receipt=Path(receipt);r=json.loads(receipt.read_text());r['after']=snapshot(repo)
    r['equal']=all(r['before'][k]==r['after'][k] for k in ['tree','code_hash','gate_code_hash'])
    receipt.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    return r


def main():
    p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--receipt',required=True,type=Path);a=p.parse_args()
    r=verify(a.repo,a.receipt);print(json.dumps(r,sort_keys=True));raise SystemExit(0 if r['equal'] else 1)


if __name__=='__main__':main()
