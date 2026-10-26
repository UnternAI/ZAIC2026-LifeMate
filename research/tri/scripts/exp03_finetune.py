from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time


def now():
    return datetime.now(timezone.utc).isoformat()


def wait_gpu(index, reserve_mib=8192, ceiling_mib=30720):

    while True:
        raw = subprocess.check_output(
            ["nvidia-smi", "--id", str(index), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        used = int(raw)
        if used + reserve_mib < ceiling_mib:
            print(f"[GPU] used={used} MiB reserve={reserve_mib} MiB ceiling={ceiling_mib} MiB", flush=True)
            return
        print(f"[wait] GPU used={used} MiB; reserve={reserve_mib} MiB; retry in 30s", flush=True)
        time.sleep(30)


if __name__ == "__main__":
    main()
