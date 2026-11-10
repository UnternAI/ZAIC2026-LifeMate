import argparse,asyncio,collections,copy,hashlib,importlib.util,json,os,sys,random
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))


def append(path,value):
 with path.open('a') as f:f.write(json.dumps(value,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())


if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--phase',choices=['ab','confirm'],default='ab');p.add_argument('--arm',choices=list(ARMS));p.add_argument('--dry-run',action='store_true');a=p.parse_args()
 if a.phase=='confirm' and not a.arm:p.error('confirmation requires arm')
 asyncio.run(main(a))
