from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field


_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")

_CLOCK_COLON = re.compile(r"(?<!\w)(\d{1,2}):(\d{2})(?!\w)")
_NUMBER = re.compile(r"(?<!\w)(-?\d+(?:\.\d+)?)(?!\w)")


_NOUN_DISTANCE = 3
_MONEY_DISTANCE = 2


@dataclass(frozen=True)
class ParamSpec:
    name: str
    type_name: str | None
    enum: tuple[str, ...]
    fmt: str | None
    xref: str | None
    xmatch: str | None
    description: str
    minimum: float | None
    maximum: float | None


@dataclass(frozen=True)
class TimeTable:
    now_stamp: str | None = None
    now_date: str | None = None
    now_time: str | None = None
    offset: str = ""
    labels: dict[str, tuple[str, ...]] = field(default_factory=dict)


def _bound(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def param_spec(name: str, spec: dict) -> ParamSpec:
    enum = spec.get("enum") if isinstance(spec.get("enum"), list) else []
    values = tuple(
        str(item)
        for item in enum
        if isinstance(item, (str, int, float)) and not isinstance(item, bool)
    )
    type_name = spec.get("type") if isinstance(spec.get("type"), str) else None
    fmt = spec.get("format") if isinstance(spec.get("format"), str) else None
    xref = spec.get("x-ref") if isinstance(spec.get("x-ref"), str) else None
    xmatch = spec.get("x-match") if isinstance(spec.get("x-match"), str) else None
    description = (
        spec.get("description") if isinstance(spec.get("description"), str) else ""
    )
    return ParamSpec(
        name=name,
        type_name=type_name,
        enum=values,
        fmt=fmt,
        xref=xref,
        xmatch=xmatch,
        description=description,
        minimum=_bound(spec.get("minimum")),
        maximum=_bound(spec.get("maximum")),
    )


def _token_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _bounded(text: str, start: int, end: int) -> bool:
    before = text[start - 1] if start else ""
    after = text[end] if end < len(text) else ""
    return not _token_char(before) and not _token_char(after)


def _phrase_hits(text: str, phrases: list[str]) -> list[str]:
    hits = []
    occupied = bytearray(len(text))
    for phrase in sorted(
        {item for item in phrases if len(item) >= 2}, key=len, reverse=True
    ):
        start = 0
        while True:
            index = text.find(phrase, start)
            if index < 0:
                break
            end = index + len(phrase)
            if not any(occupied[index:end]) and _bounded(text, index, end):
                occupied[index:end] = b"\1" * (end - index)
                hits.append(phrase)
            start = index + 1
    return hits


def _clocks(text: str) -> set[tuple[int, int]]:
    found = set()
    for match in _CLOCK_WORD.finditer(text):
        hour = int(match.group(1))
        minute = int(match.group(2) or 0)
        if hour <= 23 and minute <= 59:
            found.add((hour, minute))
    for match in _CLOCK_COLON.finditer(text):
        hour = int(match.group(1))
        minute = int(match.group(2))
        if hour <= 23 and minute <= 59:
            found.add((hour, minute))
    return found


def _enum_values(param: ParamSpec, blob: str) -> set[str]:
    return {value for value in param.enum if _phrase_hits(blob, [value])}


def _money_param(param: ParamSpec) -> bool:
    text = f"{param.name} {param.description}".casefold()
    return any(mark in text for mark in _AMOUNT_MARK)


def _description_tokens(param: ParamSpec) -> set[str]:
    return {
        token
        for token in re.findall(
            r"\w+", (param.description or "").casefold(), flags=re.UNICODE
        )
        if len(token) >= 2
    }


def _token_spans(text: str):
    return list(re.finditer(r"\w+", text.casefold(), flags=re.UNICODE))


def _near(spans, index: int, vocab: set[str], window: int) -> bool:
    for other, span in enumerate(spans):
        if abs(other - index) <= window and span.group(0) in vocab:
            return True
    return False


def _number_values(param: ParamSpec, blob: str) -> set[str] | None:
    if param.type_name not in {"integer", "number"}:
        return None
    nouns = _description_tokens(param)
    spans = _token_spans(blob)
    found = set()
    for match in _NUMBER.finditer(blob):
        raw = match.group(1)
        index = next(
            (i for i, span in enumerate(spans) if span.start() == match.start(1)), None
        )
        if index is None or not nouns or not _near(spans, index, nouns, _NOUN_DISTANCE):
            continue
        if _money_param(param) and not _near(
            spans, index, set(_MONEY), _MONEY_DISTANCE
        ):
            continue
        if param.type_name == "integer":
            if not re.fullmatch(r"-?\d+", raw):
                continue
            number = int(raw)
            text = str(number)
        else:
            number = float(raw)
            text = (
                str(int(number))
                if number.is_integer() and re.fullmatch(r"-?\d+", raw)
                else str(number)
            )
        if param.minimum is not None and number < param.minimum:
            continue
        if param.maximum is not None and number > param.maximum:
            continue
        found.add(text)
    return found


def _value_in_text(folded: str, value: str) -> bool:
    needle = value.casefold()
    if not needle:
        return False
    if re.search(r"\s", needle):
        return needle in folded
    return bool(_phrase_hits(folded, [needle]))


def _profile_values(
    param: ParamSpec, blob: str, profile: dict[str, str], fmt: str | None
) -> set[str] | None:
    if fmt or param.enum or param.xref or param.type_name not in {None, "string"}:
        return None
    folded = blob.casefold()
    description = (param.description or "").casefold()
    found = set()
    for value in profile.values():
        if _value_in_text(folded, value):
            found.add(value)
    for cue, key in _PROFILE_CUES:
        if key not in profile:
            continue
        if not any(mark in description for mark in _CUE_MARK[key]):
            continue
        if _phrase_hits(folded, [cue.casefold()]):
            found.add(profile[key])
    return found


def _quote_values(param: ParamSpec, blob: str, fmt: str | None) -> set[str] | None:
    if fmt or param.enum or param.xref or param.type_name not in {None, "string"}:
        return None
    spans = [
        piece for match in _QUOTE.finditer(blob) for piece in match.groups() if piece
    ]
    if len(spans) == 1:
        return {spans[0]}
    if len(spans) > 1:
        return set(spans)
    return set()


def _entity_lists(result):
    if (
        isinstance(result, list)
        and result
        and all(isinstance(item, dict) for item in result)
    ):
        yield result
        return
    if not isinstance(result, dict):
        return
    lists = [
        value
        for value in result.values()
        if isinstance(value, list)
        and value
        and all(isinstance(item, dict) for item in value)
    ]
    if lists:
        for items in lists:
            yield items
        return
    if "id" in result:
        yield [result]


def _one_string(value) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _entity_id(entity: dict, field_name: str):
    if (
        "id" in entity
        and isinstance(entity["id"], (str, int))
        and not isinstance(entity["id"], bool)
    ):
        return entity["id"]
    keys = [key for key in entity if key == field_name or key.endswith("_id")]
    if (
        len(keys) == 1
        and isinstance(entity[keys[0]], (str, int))
        and not isinstance(entity[keys[0]], bool)
    ):
        return entity[keys[0]]
    return None


def _xref_values(param: ParamSpec, blob: str, tools: dict, results) -> set[str] | None:
    if not param.xref or param.xref.count(".") != 1:
        return None
    app, field_name = param.xref.split(".", 1)
    found = set()
    folded = blob.casefold()
    for tool_name, result in results:
        spec = tools.get(tool_name)
        if spec is None or spec.kind != "read" or not tool_name.startswith(app + "."):
            continue
        for entities in _entity_lists(result):
            usable = []
            for entity in entities:
                identity = _entity_id(entity, field_name)
                if identity is not None:
                    usable.append((entity, identity))
            for entity, identity in usable:
                for value in entity.values():
                    text = _one_string(value)
                    if text and _value_in_text(folded, text):
                        found.add(str(identity))
                        break
    return found


def _candidates(
    param: ParamSpec, blob: str, profile, table, tools, results
) -> tuple[set[str], bool]:
    if param.xref:
        xref = _xref_values(param, blob, tools, results) or set()
        return {value for value in xref if value}, False
    found: set[str] = set()
    ambiguous = False
    fmt = _temporal_format(param)
    if param.enum:
        found |= _enum_values(param, blob)
    if fmt:
        values, time_ambiguous = _temporal_values(param, blob, table)
        found |= values
        ambiguous = ambiguous or time_ambiguous
    numbers = _number_values(param, blob)
    if numbers is not None and not fmt:
        found |= numbers
    profile_values = _profile_values(param, blob, profile, fmt)
    if profile_values is not None:
        found |= profile_values
    quotes = _quote_values(param, blob, fmt)
    if quotes is not None:
        found |= quotes
    return {value for value in found if value}, ambiguous


def _param_derivable(
    spec, text, *, profile=None, table=None, tools=None, results=(), exact=1
) -> bool:

    if spec is None:
        return False
    profile = {} if profile is None else profile
    table = TimeTable() if table is None else table
    tools = {} if tools is None else tools
    values, ambiguous = _candidates(spec, text or "", profile, table, tools, results)
    return not ambiguous and len(values) == exact
