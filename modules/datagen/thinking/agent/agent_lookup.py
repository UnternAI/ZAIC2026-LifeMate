from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping, Sequence
from copy import deepcopy
import json
import re
from typing import TYPE_CHECKING
import unicodedata

from ..model.lookup import LookupRetryTrace

if TYPE_CHECKING:
    from lmgen.harness.backends import Backend, Decision
    from lmgen.schemas.work import RoundCapture, Turn


class LookupRetryUnavailable(Exception):
    ...


def _normal_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def _contains_span(text: str, span: str) -> bool:
    return any(re.search(r"(?<!\w)" + re.escape(span) + r"(?!\w)", _normal_text(line)) is not None
               for line in text.splitlines())


def _speech_values(request: str) -> tuple[str, ...]:

    if "<user_speech>" not in request:
        return (request,)
    values = []
    for block in re.findall(r"<user_speech>(.*?)</user_speech>", request, flags=re.S):
        for line in block.splitlines():
            name, separator, value = line.strip().partition(":")
            if separator and name in ("main", "alt_plain", "alt_whisper") and value.strip():
                values.append(value.strip())
    return tuple(values)


def _free_string(schema: dict) -> bool:
    return schema.get("type") == "string" and not {"enum", "const", "pattern", "format", "x-ref"} & schema.keys()


def _fits_length(value: str, schema: dict) -> bool:
    return schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value))


def _accent_spellings(value: str, hypotheses: tuple[str, ...]) -> set[str]:
    count = len(value.split())
    spellings = set()
    for hypothesis in hypotheses:
        text = _normal_text(hypothesis)
        tokens = list(re.finditer(r"\w+", text))
        for start in range(len(tokens) - count + 1):
            span = text[tokens[start].start():tokens[start + count - 1].end()]
            if (len(span.split()) == count and all(c.isalpha() or c.isspace() for c in span)
                    and _fold_accents(span) == _fold_accents(value)):
                spellings.add(span)
    return spellings


def _grounded_change(value: object, schema: dict, request: str) -> str | list[str] | None:
    if not isinstance(value, str) or not value.strip() or not _free_string(schema):
        return None
    hypotheses = _speech_values(request)
    if not hypotheses or not all(_accent_spellings(value, (hypothesis,)) for hypothesis in hypotheses):
        return None
    spellings = _accent_spellings(value, hypotheses)
    if len(spellings) > 1:
        return None
    if any(_quoted_name(h, _normal_text(value)) for h in hypotheses):
        return None
    if spellings:
        spelling = next(iter(spellings))
        if spelling != _normal_text(value):
            if (_fits_length(spelling, schema)
                    and not any(_quoted_name(h, spelling) for h in hypotheses)):
                return spelling
            return None
    return _name_scope(value, hypotheses, schema) or None


class LookupRetryBackend:


    def __init__(
        self, solver: Backend, retry: Callable[..., Awaitable[Decision]], *, tools: Mapping[str, dict], ask_tool: str,
        record: Callable[[LookupRetryTrace], None] | None = None, grounding: bool = True,
    ):
        self.turn_gated = solver.turn_gated
        self._solver = solver
        self._retry = retry
        self._tools = tools
        self._ask_tool = ask_tool
        self._record = record
        self._used = False
        self._grounding = grounding
