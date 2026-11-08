from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lifemate.temporal_ir import resolve


def S(iso: str) -> str:
    return iso[:16]


def D(iso: str) -> datetime:
    return datetime.fromisoformat(iso)


def hm(iso: str) -> str:
    return iso[11:16]
