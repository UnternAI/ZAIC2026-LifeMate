from __future__ import annotations

from pathlib import Path


def resolve_train_catalog_path(train_catalog_path) -> Path:

    resolved = Path(train_catalog_path).resolve()
    if any(part in _FORBIDDEN_CATALOG_PARTS for part in resolved.parts):
        raise ValueError(f"refusing test-split catalog for name check: {train_catalog_path}")
    return resolved
