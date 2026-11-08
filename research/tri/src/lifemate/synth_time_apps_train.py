from __future__ import annotations

import json
from datetime import datetime, timedelta


def register(zt) -> list[dict]:
    from zaic_tools.apps.base import App, read, write
    out = []
    for cls, spec in build(App, read, write):
        zt.APPS.setdefault(cls.name, cls)
        for t in spec["tools"]:
            zt.TOOLS[t["name"]] = t["kind"]
        out.append(spec)
    return out
