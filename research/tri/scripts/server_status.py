import json
import subprocess
import sys
from pathlib import Path


def command(args):
    r = subprocess.run(args, capture_output=True, text=True)
    print(r.stdout, r.stderr, flush=True)

command(["date", "-u"])
command(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,memory.free", "--format=csv"])
command(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"])
processes = subprocess.check_output(["ps", "-eo", "pid,etime,args"], text=True)
for line in processes.splitlines():
    if any(s in line for s in ("exp02", "exp03", "train_unsloth", "gip_ft", "asr_sweep", "src/run.py")):
        print(line)
for directory in ("logs", "submissions", "outputs", "cache"):
    folder = EXP / directory
    print("DIRECTORY", folder)
    if folder.is_dir():
        entries = sorted(folder.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True)
        for p in entries[:18]:
            print(p.name, p.stat().st_size)

external = EXP / "external"
print("EXTERNAL", [str(p) for p in external.iterdir()] if external.is_dir() else "missing")
