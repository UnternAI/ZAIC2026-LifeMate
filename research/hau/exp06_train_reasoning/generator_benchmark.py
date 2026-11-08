import argparse
import concurrent.futures
import fcntl
import json
from pathlib import Path
import re
import threading
from prepare import HERE, ROOT, load, save, digest, file_hash, safe_run, source_pins
from generate import AnnotationModal, candidate_tokenizer, process_episode, prompt_text
from export import audited_result

FIXTURES=HERE/'scenarios/generator_fixtures.json'
LIMIT=36

class Budget:
    def __init__(self,out):
        self.path=out/'budget.json';self.lock=threading.Lock()
        self.value=load(self.path) if self.path.exists() else {'limit':LIMIT,'reserved':[]}
        if self.value['limit']!=LIMIT: raise ValueError('Budget changed')
    def reserve(self,key):
        with self.lock:
            if key in self.value['reserved']: return
            if len(self.value['reserved'])>=LIMIT: raise RuntimeError('Request cap reached')
            self.value['reserved'].append(key);save(self.path,self.value)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--execute',action='store_true');p.add_argument('--oracle-review',type=Path)
    a=p.parse_args();print(json.dumps(run(a.out,a.execute,a.oracle_review),ensure_ascii=False,indent=2))
