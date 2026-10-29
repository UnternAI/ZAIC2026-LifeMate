from __future__ import annotations

import json
import re
import unicodedata
from datetime import date, datetime, time, timedelta


def _norm(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).lower().replace(",", " ").replace(".", " ").split())


def _hour24(h: int, period: str | None) -> int:
    if period == "pm" and h < 12:
        return h + 12
    if period == "noon" and h < 6:
        return h + 12
    if period == "night":
        return h + 12 if 6 <= h < 12 else (0 if h == 12 else h)
    if period == "am" and h == 12:
        return 0
    return h


def _make_date(today: date, dd: int, mm: int | None, yy: int | None) -> date | None:
    try:
        if mm is None:
            d = today.replace(day=dd)
            if d < today:
                d = (today.replace(day=1) + timedelta(days=32)).replace(day=dd)
            return d
        d = date(yy or today.year, mm, dd)
        if yy is None and d < today - timedelta(days=60):
            d = date(today.year + 1, mm, dd)
        return d
    except ValueError:
        return None


ISO_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


def strings_in(obj, acc: set[str]) -> set[str]:
    if isinstance(obj, dict):
        for v in obj.values():
            strings_in(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            strings_in(v, acc)
    elif isinstance(obj, (str, int, float)) and not isinstance(obj, bool):
        acc.add(str(obj))
    return acc


def is_ref(spec: dict) -> bool:
    return "x-ref" in spec or (spec.get("type") == "array" and "x-ref" in (spec.get("items") or {}))


def is_datetime(spec: dict) -> bool:
    return spec.get("format") in ("date-time", "date") or "ISO-8601" in spec.get("description", "") \
        or "YYYY-MM-DD" in spec.get("description", "")


def seen_strings(item: dict, episode_results: list) -> set[str]:
    acc: set[str] = set()
    strings_in(item.get("context", {}), acc)
    for h in item.get("history", []):
        strings_in(h.get("tool_calls") or [], acc)
        strings_in(h.get("tool_results") or [], acc)
    for r in episode_results:
        strings_in(r, acc)
    return acc


def now_of(item: dict) -> datetime:

    from zoneinfo import ZoneInfo
    ctx = item["context"]
    n = datetime.fromisoformat(ctx["current_time"])
    return n.replace(tzinfo=ZoneInfo(ctx["timezone"])) if n.tzinfo is None else n
