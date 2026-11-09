from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from lmgen.contracts import canonical_hash
from lmgen.paths import REPO

PINS_PATH = Path(__file__).resolve().parent / "PINS.json"


class PinError(RuntimeError):
    ...


@dataclass(frozen=True)
class PinFile:
    name: str
    root: Literal["tri", "repo"]
    path: str
    sha256: str


@dataclass(frozen=True)
class PinSet:
    tri_commit: str
    files: tuple[PinFile, ...]


def load_pins(path: Path = PINS_PATH) -> PinSet:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    return PinSet(doc["tri_commit"], tuple(PinFile(**f) for f in doc["files"]))


def pins_hash(path: Path = PINS_PATH) -> str:

    return canonical_hash(json.loads(Path(path).read_text(encoding="utf-8")))


def resolve(pin: PinFile, tri: Path | None = None) -> Path:
    return (tri or tri_root()) / pin.path if pin.root == "tri" else REPO / pin.path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_dirs(pins: PinSet, tri: Path | None = None) -> list[Path]:

    dirs: list[Path] = []
    if any(p.root == "tri" for p in pins.files):
        dirs.append((tri or tri_root()) / TRI_SRC)
    dirs += sorted({resolve(p).parent for p in pins.files if p.root == "repo"})
    return dirs


def add_paths(pins: PinSet | None = None, tri: Path | None = None) -> list[Path]:

    pins = pins or load_pins()
    verify(pins, tri)
    dirs = source_dirs(pins, tri)
    for d in dirs:
        if str(d) not in sys.path:
            sys.path.append(str(d))
    return dirs


if __name__ == "__main__":
    if sys.argv[1:] == ["update"]:
        print(f"updated {len(update().files)} pins")
    else:
        verify()
        print("pins ok")
