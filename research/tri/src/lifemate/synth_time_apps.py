from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path


def _iso(d: datetime) -> str:
    return d.isoformat()


def register(zt) -> list[dict]:

    from zaic_tools.apps.base import App, read, write
    out = []
    for cls, spec in build(App, read, write):
        if cls.name not in zt.APPS:
            zt.APPS[cls.name] = cls
        for t in spec["tools"]:
            zt.TOOLS[t["name"]] = t["kind"]
        out.append(spec)
    return out


def _assert_train_catalog_path(train_catalog_path) -> None:
    resolved = Path(train_catalog_path).resolve()
    if any(part in _FORBIDDEN_CATALOG_PARTS for part in resolved.parts):
        raise ValueError(f"refusing test-split catalog for name check: {train_catalog_path}")
