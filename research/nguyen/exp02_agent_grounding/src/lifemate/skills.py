from __future__ import annotations

import re

SRC_RE = re.compile(r"[a-z_]+\.[a-z_]+")


def _ref(spec: dict) -> str | None:
    return spec.get("x-ref") or (spec.get("items") or {}).get("x-ref")
