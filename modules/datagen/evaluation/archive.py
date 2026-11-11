from modules.datagen.runtime.storage.readonly import readonly_uri

import hashlib
import json
from pathlib import Path
import sqlite3


def inspect_episode_archive(root):
    root = Path(root).resolve()
    if any(part.endswith("_environment") for part in root.parts):
        raise ValueError("forbidden archive path")
    database = root / "ledger.sqlite"
    if database.is_symlink() or not database.is_file():
        raise ValueError("ordinary episode journal required")
    with sqlite3.connect(readonly_uri(database), uri=True) as connection:
        names = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        counts = {
            name: connection.execute('SELECT count(*) FROM "' + name + '"').fetchone()[
                0
            ]
            for name in ("slots", "attempts", "dispatches", "gates")
            if name in names
        }
    manifest = root / "manifest.json"
    manifest_hash = (
        hashlib.sha256(manifest.read_bytes()).hexdigest()
        if manifest.is_file()
        else None
    )
    return {
        "scope": "historical_read_only",
        "tables": counts,
        "manifest_sha256": manifest_hash,
        "resumable": False,
        "release_eligible": False,
    }
