from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from typing import Literal

from modules.datagen.contracts.native import canonical_hash
from modules.datagen.runtime.paths import REPO

PINS_PATH = Path(__file__).with_name("dependencies.json")


class PinError(RuntimeError):
    pass


@dataclass(frozen=True)
class PinFile:
    name: str
    root: Literal["repo"]
    path: str
    sha256: str


@dataclass(frozen=True)
class PinSet:
    source_revision: str
    files: tuple[PinFile, ...]


def _resolve_path(value: str) -> Path:
    rel = PurePosixPath(value)
    if (
        rel.is_absolute()
        or not rel.parts
        or ".." in rel.parts
        or "\\" in value
        or any(part.endswith("_environment") for part in rel.parts)
    ):
        raise PinError("unsafe maintained dependency path")
    path = REPO
    for part in rel.parts:
        path = path / part
        if path.is_symlink():
            raise PinError("maintained dependency cannot be a symbolic link")
    return path


def load_pins(path: Path = PINS_PATH) -> PinSet:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(doc) != {"source_revision", "files"} or not isinstance(
        doc["source_revision"], str
    ):
        raise PinError("unsupported dependency manifest")
    files = tuple(PinFile(**item) for item in doc["files"])
    if not files or len({item.path for item in files}) != len(files):
        raise PinError("dependency pins must be nonempty and unique")
    for item in files:
        if item.root != "repo" or re.fullmatch(r"[0-9a-f]{64}", item.sha256) is None:
            raise PinError("invalid maintained dependency identity")
        _resolve_path(item.path)
    return PinSet(doc["source_revision"], files)


def pins_hash(path: Path = PINS_PATH) -> str:
    return canonical_hash(json.loads(Path(path).read_text(encoding="utf-8")))


def resolve(pin: PinFile) -> Path:
    if pin.root != "repo":
        raise PinError("only dependencies within this checkout are supported")
    return _resolve_path(pin.path)


def verify(pins: PinSet | None = None) -> None:
    pins = pins or load_pins()
    problems = []
    for pin in pins.files:
        path = resolve(pin)
        if not path.is_file():
            problems.append(f"{pin.name}: missing maintained file")
        elif hashlib.sha256(path.read_bytes()).hexdigest() != pin.sha256:
            problems.append(f"{pin.name}: checksum differs from the pin")
    if problems:
        raise PinError("; ".join(problems))
