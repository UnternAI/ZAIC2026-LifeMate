from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def digest(value: Any) -> str:

    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def file_ref(name: str, path: Path, *, relative_to: Path | None = None) -> dict:
    return {'id': name, 'path': str(path.relative_to(relative_to) if relative_to else path), 'sha256': sha256(path)}


def scope_digest(manifest: dict) -> str:

    return digest({'schema': manifest.get('schema'), 'package_id': manifest.get('package_id'),
                   'role': manifest.get('role'), 'row_contract': manifest.get('row_contract', 'authored_final_set'), 'selection_identity': manifest.get('selection_identity'),
                   'files': sorted((f.get('id'), f.get('sha256')) for f in manifest.get('files', [])),
                   'known_holds': manifest.get('known_holds', []),
                   'rows_file': manifest.get('rows_file'), 'index_file': manifest.get('index_file'),
                   'episodes_file': manifest.get('episodes_file')})


def jsonl(path: Path) -> list[dict]:
    with path.open(encoding='utf-8') as source:
        return [json.loads(line) for line in source if line.strip()]
