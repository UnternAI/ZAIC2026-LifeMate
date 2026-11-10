from __future__ import annotations

from datetime import date, datetime, timedelta


def iso(d: datetime) -> str:
    return d.isoformat(timespec="seconds")


def future_slot(rng, now: datetime, days=(1, 9), hours=(7, 20), minute_step=15) -> datetime:
    d = now.date() + timedelta(days=rng.randint(*days))
    h = rng.randint(*hours)
    m = rng.choice(range(0, 60, minute_step))
    return datetime(d.year, d.month, d.day, h, m, tzinfo=now.tzinfo)
