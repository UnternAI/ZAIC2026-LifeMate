from __future__ import annotations

import re
from datetime import datetime
from functools import lru_cache
from typing import Any

from pydantic import JsonValue


_ISO = r"\d{4}-\d{2}-\d{2}(?:[T ]\d{1,2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?"


_BRACKET = re.compile(rf"{OPEN}([^{OPEN}{CLOSE}]*){CLOSE}\s*=\s*({_STATED})", re.I)


_NUM = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)%?"


@lru_cache(maxsize=1)
def _libs() -> tuple[Any, Any]:
    from modules.agent.v75 import temporal_ir
    from modules.datagen.sources.curriculum import arithmetic

    return temporal_ir, arithmetic


def eval_temporal(expr: str, now: str | None = None, *, spoken: bool = False) -> str | None:

    ir = _libs()[0]
    if not spoken:
        return ir.resolve(expr)
    return ir.resolve_ctx(expr, parse_now(now))


def _calc(expr: str, now: str | None) -> dict | None:
    r = _libs()[1].calc(expr, now)
    return r if r.get("ok") else None


def _render(v: JsonValue) -> str:
    return ("true" if v else "false") if isinstance(v, bool) else str(v)


def eval_arith(expr: str, now: str | None = None) -> str | None:

    r = _calc(expr, now)
    return None if r is None else _render(r["result"])


def midnight_date(value: JsonValue) -> str | None:

    m = _MIDNIGHT.fullmatch(value.strip()) if isinstance(value, str) else None
    return m.group(1) if m else None


def calc_value_any(expr: str, now: str | None = None) -> "JsonValue | None":

    value = calc_value(expr, now)
    return value if value is not None else calc_value(expr, now, spoken=True)


def fit_param_format(value: JsonValue | None, schema: dict) -> JsonValue | None:

    if schema.get("format") == "date":
        return midnight_date(value) or value
    return value


def same_value(a: JsonValue, b: JsonValue) -> bool:

    if isinstance(a, bool) or isinstance(b, bool):
        return _render(a).lower() == _render(b).lower()

    da, db = midnight_date(a), midnight_date(b)
    if (da or db) and (da or str(a).strip()) == (db or str(b).strip()):
        return True
    for conv in (float, _instant):
        try:
            return conv(str(a)) == conv(str(b))
        except (ValueError, TypeError):
            continue
    return str(a).strip() == str(b).strip()


def brackets(text: str, *, spoken: bool = False) -> list[tuple[str, str, int]]:

    rx = _BRACKET_SPOKEN if spoken else _BRACKET
    return [(m.group(1).strip(), m.group(2), m.start()) for m in rx.finditer(text)]


_ISO_DAY = re.compile(r"\d{4}-\d{1,2}-\d{1,2}")


def arith_claims(text: str) -> list[tuple[str, str, int]]:


    return [
        (clean(m.group("expr")), clean(m.group("res")), m.start())
        for m in _ARITH.finditer(text.translate(_MINUS))

        if not _ISO_DAY.fullmatch(m.group("expr").strip())
    ]
