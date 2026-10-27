import argparse
import os
from pathlib import Path
import signal
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--target-pid", type=int, required=True)
p.add_argument("--wait-pid", type=int, required=True)
a = p.parse_args()


if b"exp02" not in command(a.wait_pid):
    raise SystemExit("Original exp02 job already finished; no hold needed")
os.kill(a.target_pid, signal.SIGSTOP)
print(f"Held controller {a.target_pid}; existing child stages can finish", flush=True)
