from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone


DT = r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{1,2}):(\d{2})(?::(\d{2}))?)?\s*(Z|[+-]\d{2}:?\d{2})?"
DT_RE = re.compile(DT)


DEFAULT_OFFSET = timedelta(hours=7)


def _dt(m, default: timedelta = DEFAULT_OFFSET) -> datetime:

    d, hh, mm, ss, tz = m.groups()
    base = datetime.fromisoformat(d)
    if hh is not None:
        base = base.replace(hour=int(hh), minute=int(mm), second=int(ss or 0))
    if tz in (None, ""):
        off = default
    elif tz == "Z":
        off = timedelta(0)
    else:
        t = tz.replace(":", "")
        off = (1 if t[0] == "+" else -1) * timedelta(hours=int(t[1:3]), minutes=int(t[3:5]))
    return base.replace(tzinfo=timezone(off))


def _iso(d: datetime) -> str:
    s = d.isoformat()
    return s


def resolve(expr: str, default: timedelta = DEFAULT_OFFSET) -> str | None:

    try:
        return _resolve(expr, default)
    except (ValueError, OverflowError, KeyError, IndexError, TypeError):
        return None


TIME_RE = re.compile(r"(\d{1,2})\s*[:h]\s*(\d{2})(?!\d)")


_NUM = r"\d+(?:[.,]\d+)?"


def _num_value(tok: str) -> float:
    return float(tok.replace(",", "."))


def _fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.6f}".rstrip("0").rstrip(".")


_CMP = r"(?:<=|>=|==|<|>|=)"


def _is_span(expr: str) -> bool:
    return _span_parts(_words_to_digits(expr.strip().lower())) is not None


def rewrite_last(text: str, solver=None) -> str | None:

    solver = solver or resolve
    if not text.endswith(CLOSE):
        return None
    i = text.rfind(OPEN)
    if i < 0:
        return None
    inner = text[i + 1:-1]

    m = re.search(r"(?<![<>=!])=(?!=)", inner)
    expr = inner[:m.start()] if m else inner
    res = solver(expr)
    if res is None:
        return None
    return f"{text[:i]}{OPEN}{expr.strip()}{CLOSE} = {res}"


def last_expr(text: str) -> str | None:

    if not text.endswith(CLOSE):
        return None
    i = text.rfind(OPEN)
    return text[i + 1:-1] if i >= 0 else None
