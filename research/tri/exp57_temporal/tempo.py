from __future__ import annotations

import random
from datetime import datetime, timedelta


def iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + TZ


def parse(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=None)


def at(day: datetime, h: int, m: int) -> datetime:
    return day.replace(hour=h, minute=m, second=0, microsecond=0)
