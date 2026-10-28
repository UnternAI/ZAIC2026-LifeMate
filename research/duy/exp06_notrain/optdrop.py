from __future__ import annotations

import re
from typing import Any

CLASSES = {"enum": ("enum",), "free": ("free",), "both": ("enum", "free")}
KEEP_NAMES = frozenset({"name", "title", "location"})
KEEP_SUFFIXES = ("_name", "_title", "_location")


def is_window_param(p: dict) -> bool:

    return (p.get("format") in ("date", "date-time", "time") or
            bool(re.search(r"YYYY-MM-DD|ISO-8601|HH:MM", p.get("description") or "")))


def flat_one_of(one_of: Any) -> set:

    out: set = set()
    for grp in one_of or []:
        if isinstance(grp, (list, tuple, set)):
            out.update(x for x in grp if isinstance(x, str))
        elif isinstance(grp, str):
            out.add(grp)
    return out


def is_creation(tool) -> bool:
    return any(not tool.props.get(k, {}).get("x-ref") for k in tool.required)


def drop_class(key: str, p: dict) -> str:

    if not isinstance(p, dict) or p.get("x-ref") or is_window_param(p):
        return ""
    if "enum" in p:
        return "enum"
    if (p.get("type") == "string" and p.get("x-match") == "fuzzy" and key not in KEEP_NAMES
            and not key.endswith(KEEP_SUFFIXES)):
        return "free"
    return ""


def droppable_keys(tool, args: dict, mode: str = "both") -> list:

    if tool is None or tool.kind != "write" or not isinstance(args, dict) or not args or not is_creation(tool):
        return []
    req, one_of = set(tool.required), flat_one_of(tool.one_of)
    return [k for k in args if k in tool.props and k not in req and k not in one_of
            and drop_class(k, tool.props[k]) in CLASSES[mode]]
