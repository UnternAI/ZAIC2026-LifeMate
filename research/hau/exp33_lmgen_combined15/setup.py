import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]


SOURCE = RUNTIME / "source" / REV


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def install(rev, name, root):
    if any(p.endswith("_environment") for p in Path(name).parts):
        raise ValueError("Forbidden source path")
    raw = git("show", f"{rev}:{name}")
    dest = root / name
    if dest.exists() and dest.read_bytes() != raw:
        raise RuntimeError(f"Preserving different existing file: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(raw)


if __name__ == "__main__":
    main()
