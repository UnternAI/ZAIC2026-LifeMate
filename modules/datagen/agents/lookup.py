from __future__ import annotations

from collections.abc import Awaitable
from collections.abc import Callable
from collections.abc import Mapping
from collections.abc import Sequence
from copy import deepcopy
import json
import re
from typing import TYPE_CHECKING
import unicodedata

from modules.datagen.contracts.lookup import LookupRetryTrace

if TYPE_CHECKING:
    from modules.datagen.runtime.episode.backends import Backend
    from modules.datagen.runtime.episode.backends import Decision
    from modules.datagen.contracts.episodes.work import RoundCapture
    from modules.datagen.contracts.episodes.work import Turn


class LookupRetryUnavailable(Exception):
    ...


def _normal_text(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def _contains_span(text: str, span: str) -> bool:
    return any(
        re.search(r"(?<!\w)" + re.escape(span) + r"(?!\w)", _normal_text(line))
        is not None
        for line in text.splitlines()
    )


def _speech_values(request: str) -> tuple[str, ...]:

    if "<user_speech>" not in request:
        return (request,)
    values = []
    for block in re.findall(r"<user_speech>(.*?)</user_speech>", request, flags=re.S):
        for line in block.splitlines():
            name, separator, value = line.strip().partition(":")
            if (
                separator
                and name in ("main", "alt_plain", "alt_whisper")
                and value.strip()
            ):
                values.append(value.strip())
    return tuple(values)


def _free_string(schema: dict) -> bool:
    return (
        schema.get("type") == "string"
        and not {"enum", "const", "pattern", "format", "x-ref"} & schema.keys()
    )


def _fits_length(value: str, schema: dict) -> bool:
    return (
        schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value))
    )


def _accent_spellings(value: str, hypotheses: tuple[str, ...]) -> set[str]:
    count = len(value.split())
    spellings = set()
    for hypothesis in hypotheses:
        text = _normal_text(hypothesis)
        tokens = list(re.finditer(r"\w+", text))
        for start in range(len(tokens) - count + 1):
            span = text[tokens[start].start() : tokens[start + count - 1].end()]
            if (
                len(span.split()) == count
                and all(c.isalpha() or c.isspace() for c in span)
                and _fold_accents(span) == _fold_accents(value)
            ):
                spellings.add(span)
    return spellings


def _grounded_change(
    value: object, schema: dict, request: str
) -> str | list[str] | None:
    if not isinstance(value, str) or not value.strip() or not _free_string(schema):
        return None
    hypotheses = _speech_values(request)
    if not hypotheses or not all(
        _accent_spellings(value, (hypothesis,)) for hypothesis in hypotheses
    ):
        return None
    spellings = _accent_spellings(value, hypotheses)
    if len(spellings) > 1:
        return None
    if any(_quoted_name(h, _normal_text(value)) for h in hypotheses):
        return None
    if spellings:
        spelling = next(iter(spellings))
        if spelling != _normal_text(value):
            if _fits_length(spelling, schema) and not any(
                _quoted_name(h, spelling) for h in hypotheses
            ):
                return spelling
            return None
    return _name_scope(value, hypotheses, schema) or None


def _scope_candidate(
    read_name: str, args: dict, field: str, values: list[str], prior: Sequence[Turn]
) -> dict | None:
    allowed = [
        value
        for value in values
        if not any(
            turn.call == {"name": read_name, "arguments": {**args, field: value}}
            for turn in prior
        )
    ]
    if not allowed:
        return None
    return {
        "name": read_name,
        "arguments": deepcopy(args),
        "narrowing": {"field": field, "allowed_values": allowed},
    }


def _read_probe_scope(
    capture: RoundCapture,
    prior: Sequence[Turn],
    proposal: Decision,
    tools: Mapping[str, dict],
    *,
    review_folded_queries: bool = False,
) -> dict | None:
    last = prior[-1]
    if (
        last.round != capture.round - 1
        or not last.call
        or proposal.call.get("name") != last.call.get("name")
    ):
        return None
    read_name = last.call.get("name")
    if not isinstance(read_name, str):
        return None
    read = tools.get(read_name, {})
    args, proposed = last.call.get("arguments"), proposal.call.get("arguments")
    if (
        read.get("kind") != "read"
        or not isinstance(args, dict)
        or not isinstance(proposed, dict)
        or args.keys() != proposed.keys()
    ):
        return None
    changed = [field for field in args if args[field] != proposed[field]]
    if len(changed) != 1:
        return None
    field = changed[0]
    schema = read.get("parameters", {})
    required = set(schema.get("required", ()))
    if not required <= args.keys() or field not in required:
        return None
    evidence = _visible_empty_bucket(capture, last)
    if evidence is None:
        return None
    _, request = evidence
    value_schema = schema.get("properties", {}).get(field, {})
    values = _grounded_change(args[field], value_schema, request)
    if not isinstance(values, list):
        return None


    folded_full_query = (
        review_folded_queries
        and isinstance(proposed[field], str)
        and _fold_accents(proposed[field]) == _fold_accents(args[field])
    )
    if proposed[field] not in values and not folded_full_query:
        return None
    return _scope_candidate(read_name, args, field, values, prior)


class LookupRetryBackend:


    def __init__(
        self,
        solver: Backend,
        retry: Callable[..., Awaitable[Decision]],
        *,
        tools: Mapping[str, dict],
        ask_tool: str,
        record: Callable[[LookupRetryTrace], None] | None = None,
        grounding: bool = True,
        review_read_probes: bool = False,
        review_folded_queries: bool = False,
    ):
        self.turn_gated = solver.turn_gated
        self._solver = solver
        self._retry = retry
        self._tools = tools
        self._ask_tool = ask_tool
        self._record = record
        self._used = False
        self._grounding = grounding
        self._review_read_probes = review_read_probes
        self._review_folded_queries = review_folded_queries
