import asyncio
from collections import defaultdict, Counter
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))


BASE=OUT.parent/'disambig_think'

def signature(calls):
    return [(c['function']['name'],json.loads(c['function']['arguments']) if isinstance(c['function']['arguments'],str) else c['function']['arguments']) for c in calls]


if __name__=='__main__':asyncio.run(main())
