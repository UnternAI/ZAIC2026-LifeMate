from __future__ import annotations

import math
import re
from datetime import date

EMPTY = (None, "", [], {})

_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DATETIME = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$"
)
_TIME = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$")


def catalog_tools(catalog) -> dict:

    if catalog is None:
        return {}
    if isinstance(catalog, list):
        return {t["name"]: t for t in catalog}
    if "tools" in catalog:
        return {t["name"]: t for t in catalog["tools"]}
    if "apps" in catalog:
        return {t["name"]: t for a in catalog["apps"] for t in a.get("tools", [])}
    return catalog


def is_type(v, t: str | None) -> bool:
    return {
        "string": lambda x: isinstance(x, str),
        "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
        "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
        "boolean": lambda x: isinstance(x, bool),
        "array": lambda x: isinstance(x, list),
        "object": lambda x: isinstance(x, dict),
    }.get(t, lambda x: True)(v)


def format_ok(v, fmt: str) -> bool:
    if not isinstance(v, str):
        return False
    if fmt == "date":
        m = _DATE.match(v)
    elif (
        fmt == "date-time"
    ):
        m = _DATETIME.match(v)
    elif fmt == "time":
        return (
            bool(_TIME.match(v))
            and int(v.split(":")[0]) < 24
            and int(v.split(":")[1]) < 60
        )
    else:
        return True
    if not m:
        return False
    try:
        date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return False
    if fmt == "date-time":
        hh, mm = v[11:13], v[14:16]
        return int(hh) < 24 and int(mm) < 60
    return True


def schema_validate(calls, catalog, allowed=None) -> list[dict]:

    if isinstance(calls, dict):
        calls = [calls]
    out = []
    for c in calls:
        name = c.get("name") if isinstance(c, dict) else None
        err = schema_error(
            name,
            (c.get("arguments") if isinstance(c, dict) else None) or {},
            catalog,
            allowed,
        )
        out.append({"name": name, "ok": err is None, "error": err})
    return out


from hashlib import sha256
import json
from pathlib import Path

DIALECT_ID = "official_tool_schema_strict_v1"
TEMPORAL_POLICY_ID = "native_temporal_ranges_v1"


FORMATS = frozenset({"date", "date-time", "time"})


class DialectError(ValueError):
    def __init__(self, code, message):
        self.code = code
        super().__init__(message)


def check_node(schema, *, parameters_root=False):

    if not isinstance(schema, dict):
        raise DialectError("malformed_schema", "schema node must be an object")
    if set(schema) - SUPPORTED_KEYWORDS:
        raise DialectError("unsupported_schema", "unsupported tool schema constraint")
    kind = schema.get("type")
    if "x-match" in schema and (kind != "string" or schema["x-match"] != "fuzzy"):
        raise DialectError(
            "unsupported_schema", "x-match supports only fuzzy on string values"
        )
    if "x-one-of" in schema:
        if not parameters_root or kind != "object":
            raise DialectError("unsupported_schema", "x-one-of is parameters-root only")
        groups = schema["x-one-of"]
        properties = schema.get("properties", {})
        if (
            type(groups) is not list
            or not isinstance(properties, dict)
            or any(
                type(group) is not list
                or not group
                or any(type(key) is not str or key not in properties for key in group)
                for group in groups
            )
        ):
            raise DialectError(
                "malformed_schema", "x-one-of requires nonempty declared-name groups"
            )
    for keyword in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if keyword not in schema:
            continue
        bound = schema[keyword]
        if type(bound) not in (int, float) or (
            type(bound) is float and not math.isfinite(bound)
        ):
            raise DialectError(
                "malformed_schema", "numeric bound must be a finite number"
            )
        if keyword.startswith("exclusive") and kind not in ("integer", "number"):
            raise DialectError(
                "unsupported_schema", "exclusive bounds require numeric schema"
            )
    if "format" in schema:
        fmt = schema["format"]
        if type(fmt) is not str:
            raise DialectError(
                "malformed_schema", "format declaration must be a string"
            )
        if fmt not in FORMATS:
            raise DialectError("unsupported_format", "unsupported tool schema format")
        if kind != "string":
            raise DialectError(
                "unsupported_schema", "temporal format requires string schema"
            )


def validate_temporal(value, fmt):

    native = {"date": _DATE, "date-time": _DATETIME, "time": _TIME}[fmt]
    if not format_ok(value, fmt) or native.fullmatch(value) is None:
        raise DialectError("temporal_policy", "invalid native temporal value")
    if fmt == "date":
        return
    if fmt == "time":
        seconds = value.split(":")[2:]
        valid = not seconds or int(seconds[0]) < 60
    else:
        match = re.fullmatch(
            r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::(?P<second>\d{2})(?:\.\d+)?)?"
            r"(?:Z|[+-](?P<offset_hour>\d{2}):?(?P<offset_minute>\d{2}))?",
            value,
        )

        second, hour, minute = match.group("second", "offset_hour", "offset_minute")
        valid = (
            (second is None or int(second) < 60)
            and (hour is None or int(hour) < 24)
            and (minute is None or int(minute) < 60)
        )
    if not valid:
        raise DialectError(
            "temporal_policy", "seconds or offset outside supported range"
        )


def validate_call(name, arguments, declaration):

    error = schema_error(name, arguments, {name: declaration})
    if error is not None:
        raise DialectError("argument_constraint", error)
