from __future__ import annotations

import json
import re
from typing import Any

from modules.datagen.checks.episode import TurnCtx
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode import unknown
from modules.datagen.checks.episode.calc import canonical
from modules.datagen.checks.episode.calc import claims_in_note
from modules.datagen.checks.episode.calc import default_api
from modules.datagen.checks.episode.calc import derived_verified
from modules.datagen.checks.episode.calc import spoken as is_spoken
from modules.datagen.checks.episode.calc import verified_results
from modules.datagen.checks.episode.calc import _stated_before
from modules.datagen.checks.episode.provenance import _text_has
from modules.datagen.checks.episode.textutil import contains_term
from modules.datagen.checks.episode.textutil import names_option
from modules.datagen.checks.episode.textutil import leaves
from modules.datagen.contracts.native import GateResult

NAME = "VALUE_SUPPORT"

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


def _now(messages: list[dict]) -> str | None:
    system = next((str(m.get("content") or "") for m in messages if m.get("role") == "system"), "")
    m = _NOW.search(system)
    return m.group(1) if m else None


def _context_block(messages: list[dict]) -> str:
    system = next((str(m.get("content") or "") for m in messages if m.get("role") == "system"), "")
    m = _CONTEXT_BLOCK.search(system)
    return m.group(1) if m else ""


def _visible(messages: list[dict]) -> tuple[str, list[Any]]:

    text, results = [_context_block(messages)], []
    for m in messages:
        if m.get("role") == "system":
            continue
        text.append(str(m.get("content") or ""))
        for tc in m.get("tool_calls") or ():
            text.append(json.dumps(tc, ensure_ascii=False))
        if m.get("role") == "tool":
            try:
                results.append(json.loads(m.get("content") or "null"))
            except (TypeError, ValueError):
                continue
    return "\n".join(text), results
