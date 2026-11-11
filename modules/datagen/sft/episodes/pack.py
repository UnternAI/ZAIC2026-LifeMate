from __future__ import annotations

from modules.datagen.runtime.storage.readonly import readonly_uri

import gzip
import hashlib
import os
import sqlite3
import tarfile
import tempfile
from collections.abc import Iterable
from pathlib import Path

from modules.datagen.sft.episodes import ExportError
from modules.datagen.runtime.paths import RunDir


SKIP_DIRS = {"pack"}


class PackError(ExportError):


    def __init__(self, files: list[str]):
        super().__init__(
            f"{len(files)} file(s) hold key-shaped strings, pack refused: "
            + ", ".join(files[:20])
        )
        self.files = files


def _ledger_copy(path: Path, dest: Path) -> None:

    src = sqlite3.connect(readonly_uri(path), uri=True)
    dst = sqlite3.connect(dest)
    try:
        src.backup(dst)
    finally:
        src.close()
        dst.close()
