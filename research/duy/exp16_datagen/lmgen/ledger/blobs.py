from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

from lmgen.contracts import ArtifactRef, canonical_bytes


class BlobStore:


    def __init__(self, root: Path):
        self.root = Path(root)

    def _path(self, sha: str) -> Path:
        return self.root / sha[:2] / sha


    def get(self, sha: str) -> bytes:

        data = self._path(sha).read_bytes()
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"blob {sha} is corrupt")
        return data

    def get_json(self, sha: str) -> dict:
        return json.loads(self.get(sha))


class HashOnlyBlobs:


    def get(self, sha: str) -> bytes:
        raise KeyError(f"{sha}: hash-only store keeps no payloads")

    def get_json(self, sha: str) -> dict:
        return json.loads(self.get(sha))
