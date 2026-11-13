from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from modules.datagen.contracts.native import GateResult
from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode import trained_turns
from modules.datagen.checks.episode import unknown
from modules.datagen.checks.episode.textutil import parse_number
from modules.datagen.checks.episode.textutil import same_number

NAME = "CALC"
_NUM_TOKEN = re.compile(r"\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class Claim:
    kind: str
    expr: str
    stated: str
    offset: int
    expected: str | None
    round: int


    day: str | None = None

    @property
    def ok(self) -> bool:
        if self.expected is None:
            return False
        if self.kind == "temporal":
            return self.stated == self.expected or (self.day is not None and self.stated == self.day)
        a, b = (
            parse_number(self.stated.replace(",", "")),
            parse_number(str(self.expected)),
        )
        return a is not None and b is not None and same_number(a, b)


def canonical(value: Any) -> str:

    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return str(int(value)) if float(value).is_integer() else str(float(value))
    n = (
        parse_number(str(value).replace(",", ""))
        if re.fullmatch(r"-?\d[\d,]*(\.\d+)?", str(value))
        else None
    )
    return canonical(n) if n is not None else str(value)


def spoken(ctx: Any) -> bool:

    return bool(getattr(getattr(ctx, "cfg", None), "temporal_spoken", None))


def _stated_before(note: str, c: Claim) -> bool:
    head = note[: c.offset]
    if c.kind == "temporal":
        return c.expected is not None and c.expected in head
    n = (
        parse_number(str(c.expected).replace(",", ""))
        if c.expected is not None
        else None
    )
    if n is None:
        return False


    if any(
        (v := parse_number(t)) is not None and same_number(v, n)
        for t in _NUM_TOKEN.findall(c.expr)
    ):
        return False
    return any(
        (v := parse_number(t.replace(",", ""))) is not None and same_number(v, n)
        for t in _NUM_TOKEN.findall(head)
    )


def _param_format(case: Any, path: str) -> str | None:

    m = re.fullmatch(r"call_(\d+)\.(.+)", path)
    if not m or int(m.group(1)) >= len(case.gold.calls):
        return None
    name = case.gold.calls[int(m.group(1))].get("name")
    for app in (case.public.catalog or {}).get("apps", []):
        for tool in app.get("tools", []):
            if tool.get("name") == name:
                prop = (tool.get("parameters") or {}).get("properties", {})
                return (prop.get(m.group(2)) or {}).get("format")
    return None


def derived_verified(value: Any, fmt: str | None, results: dict[str, str]) -> bool:

    v = canonical(value)
    if v in results:
        return True
    if fmt == "date" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", v):
        return any(r.startswith(f"{v}T") for r in results)
    if fmt == "time" and (m := re.fullmatch(r"(\d{1,2}):(\d{2})(?::00)?", v)):
        hm = f"{int(m.group(1)):02d}:{m.group(2)}"
        return any(re.search(rf"T{hm}(?::00)?(?:[+-]|Z|$)", r) for r in results)
    return False


def _derived_paths(case: Any) -> dict[str, Any]:

    prov = case.gold.provenance or {}
    out: dict[str, Any] = {}
    for path, kind in prov.items():
        m = re.fullmatch(r"call_(\d+)\.(.+)", path)
        if kind == "calc" and m and int(m.group(1)) < len(case.gold.calls):
            out[path] = (case.gold.calls[int(m.group(1))].get("arguments") or {}).get(
                m.group(2)
            )
    return out
