import os
from pathlib import Path
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[2]
pid=int(sys.argv[1])
while True:
    try: os.kill(pid,0)
    except ProcessLookupError: break
    time.sleep(15)
