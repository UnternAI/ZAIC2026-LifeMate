from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from modules.datagen.contracts.native import Contract, canonical_hash


def _immutable_json(path: Path, value: dict) -> None:

    import os
    import stat
    from modules.datagen.contracts.native import canonical_bytes
    from modules.datagen.sources.authored.repair import prepare_repair_destination, _open_dir

    raw = canonical_bytes(value)
    prepare_repair_destination(path.parent)
    parent = _open_dir(path.parent.absolute())
    try:
        try:
            fd = os.open(path.name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                         0o600, dir_fd=parent)
        except FileExistsError:
            fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=parent)
            with os.fdopen(fd, "rb") as stream:
                if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode) or stream.read(len(raw) + 1) != raw:
                    raise ValueError(f"immutable binding conflict: {path}") from None
        else:
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.fsync(parent)
    finally:
        os.close(parent)


def blind_handoff(pack: Path, manifest_sha256: str, lineage: str) -> dict:
    return {"pack": str(pack), "manifest_sha256": manifest_sha256,
            "lineage": lineage, "status": "awaiting_fresh_blind_gates",
            "fresh_context": True, "release_eligible": False, "accepted_sft_rows": 0}
