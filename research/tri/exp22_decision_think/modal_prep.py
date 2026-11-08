import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
