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

    @property
    def ok(self) -> bool:
        if self.expected is None:
            return False
        if self.kind == "temporal":
            return self.stated == self.expected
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


def _stated_before(note: str, c: Claim) -> bool:
    head = note[: c.offset]
    if c.kind == "temporal":
        return c.expected is not None and c.expected in head
    n = (
        parse_number(str(c.expected).replace(",", ""))
        if c.expected is not None
        else None
    )
    return n is not None and any(
        (v := parse_number(t.replace(",", ""))) is not None and same_number(v, n)
        for t in _NUM_TOKEN.findall(head)
    )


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
