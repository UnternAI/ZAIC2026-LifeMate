from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime

from modules.agent.v75.temporal_ir import now_from_prompt
from modules.agent.v75.temporal_ir import resolve_ctx

from modules.datagen.contracts.thinking import ThinkingCriterion
from modules.datagen.contracts.thinking import ThinkingStatus

ISO_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{1,2}:\d{2}(?::\d{2})?)?(?:Z|[+-]\d{2}:?\d{2})?$"
)


HM_RE = re.compile(r"^(\d{1,2}):(\d{2})$")
DAY_RE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class TemporalCheck:
    criterion_id: ThinkingCriterion
    status: ThinkingStatus
    observed: str
    expected: str
    evidence: str
    applicable: bool = True


def temporal_values(arguments: dict) -> dict[str, str]:

    out: dict[str, str] = {}

    def walk(path: str, value) -> None:
        if isinstance(value, str) and ISO_RE.match(value.strip()):
            out[path] = value.strip()
        elif isinstance(value, dict):
            for k, v in value.items():
                walk(f"{path}.{k}" if path else k, v)
        elif isinstance(value, list):
            for i, v in enumerate(value):
                walk(f"{path}[{i}]", v)

    walk("", arguments or {})
    return out


_NUMERIC = re.compile(r"^-?\d+(?:\.\d+)?$")
_GROUPED = re.compile(r"-?\d{1,3}(?:[.,]\d{3})+(?![\d])|-?\d+(?:[.,]\d+)?")


def _same(a: str, b: str) -> bool:

    if a == b:
        return True
    ha, hb = HM_RE.match(a), HM_RE.match(b)
    if ha or hb:
        return bool(ha and hb) and (int(ha.group(1)), ha.group(2)) == (
            int(hb.group(1)),
            hb.group(2),
        )
    try:
        da, db = datetime.fromisoformat(a), datetime.fromisoformat(b)
    except ValueError:
        return False
    if len(a) == 10 or len(b) == 10:
        return da.date() == db.date()
    return da == db


def ir_steps(
    thinking: str, now: datetime | None, ext: bool = False
) -> list[tuple[str, str | None, str | None]]:

    steps = []
    for m in IR_RE.finditer(thinking or ""):
        expr = m.group(1).strip()
        written = None
        if m.group(2):
            r = RESULT_RE.search(m.group(2))
            written = r.group(0) if r else m.group(2).strip()
        steps.append((expr, written, resolve_ctx(expr, now, ext=ext)))
    return steps


def visible_without_time_table(prompt: str) -> str:

    return TABLE_RE.sub("", prompt)


def uses_ext_resolver(prompt: str) -> bool:

    from modules.agent.v75.prompt import RULES_V2US_EN2_AOD, RULES_V2US_EN2_AOD2

    return (prompt or "").lstrip().startswith((RULES_V2US_EN2_AOD2, RULES_V2US_EN2_AOD))


def check_teacher_response(
    prompt: str, reasoning: str, tool_calls: list[dict]
) -> TemporalCheck:

    args = {}
    for i, c in enumerate(tool_calls or []):
        fn = c.get("function") or c
        raw = fn.get("arguments") or {}
        try:
            parsed = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            parsed = {}
        args[f"call{i}"] = parsed
    return check_temporal(prompt, reasoning, args)
