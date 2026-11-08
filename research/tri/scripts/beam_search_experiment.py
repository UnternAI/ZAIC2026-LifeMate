import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

home=Path.home()


out.mkdir(exist_ok=True)

ids=tri/'cache/asr_dev_persona_ids.txt'
env=dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
         HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONUNBUFFERED='1', PYTHONPATH=str(repo))

(out/'manifest.json').write_text(json.dumps(manifest,indent=2))


results={}
base=None

(out/'summary.json').write_text(json.dumps({'manifest':manifest,'results':results},ensure_ascii=False,indent=2))
print('DONE_ALL',flush=True)
