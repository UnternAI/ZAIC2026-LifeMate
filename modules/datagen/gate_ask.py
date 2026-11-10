from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .ask_shape import ask_count_rejected, ask_shape_rejected, askable_names, underivable_target
from .rule4 import ASK_ALL_REQUIRED

ASK_TOOL = "sys.ask_missing_info"
GATE_NAME = "ask"


_FUNC = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)
_MSG = re.compile(r"<\|im_start\|>([A-Za-z0-9_]+)\n?")

_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")

_CLOCK_COLON = re.compile(r"(?<!\w)(\d{1,2}):(\d{2})(?!\w)")
_NUMBER = re.compile(r"(?<!\w)(-?\d+(?:\.\d+)?)(?!\w)")

_SPEECH = re.compile(r"<user_speech\b[^>]*>(.*?)</user_speech>", re.S)
_MAIN = re.compile(r"(?m)^main:\s*(.*)$")
_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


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
class ToolSpec:
    name: str
    kind: str
    params: dict[str, ParamSpec]
    askable: frozenset[str]
    ask_schema: dict


@dataclass(frozen=True)
class TimeTable:
    now_stamp: str | None = None
    now_date: str | None = None
    now_time: str | None = None
    offset: str = ""
    labels: dict[str, tuple[str, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class AskGate:
    enabled: bool = False
    allow_multi: bool = False
    ask_all_required: bool = ASK_ALL_REQUIRED
    derivable_candidates: int = 1


@dataclass(frozen=True)
class Verdict:
    reasons: tuple[str, ...]
    summary: str
    multi_param: bool
    flagged: bool


def _bound(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value


def _param_spec(name: str, spec: dict) -> ParamSpec:
    enum = spec.get("enum") if isinstance(spec.get("enum"), list) else []
    values = tuple(
        str(item) for item in enum
        if isinstance(item, (str, int, float)) and not isinstance(item, bool)
    )
    type_name = spec.get("type") if isinstance(spec.get("type"), str) else None
    fmt = spec.get("format") if isinstance(spec.get("format"), str) else None
    xref = spec.get("x-ref") if isinstance(spec.get("x-ref"), str) else None
    xmatch = spec.get("x-match") if isinstance(spec.get("x-match"), str) else None
    description = spec.get("description") if isinstance(spec.get("description"), str) else ""
    return ParamSpec(
        name=name, type_name=type_name, enum=values, fmt=fmt, xref=xref, xmatch=xmatch,
        description=description, minimum=_bound(spec.get("minimum")), maximum=_bound(spec.get("maximum")),
    )


def _tool_spec(fn: dict) -> ToolSpec | None:
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        return None
    description = fn.get("description") if isinstance(fn.get("description"), str) else ""
    schema = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {}
    props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
    params = {}
    for key, spec in props.items():
        if isinstance(key, str) and isinstance(spec, dict):
            params[key] = _param_spec(key, spec)
    required = schema.get("required") if isinstance(schema.get("required"), list) else []
    one_of = schema.get("x-one-of") if isinstance(schema.get("x-one-of"), list) else []
    ask_schema = {"required": list(required), "x-one-of": one_of}
    return ToolSpec(
        name=name, kind=_kind(description), params=params,
        askable=frozenset(askable_names(schema)), ask_schema=ask_schema,
    )


def _parse_tools(system: str) -> dict[str, ToolSpec]:
    match = re.search(r"<tools>\s*(.*?)\s*</tools>", system, re.S)
    if not match:
        return {}
    body = match.group(1).strip()
    raw_items = []
    if body.startswith("["):
        try:
            parsed = json.loads(body)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            raw_items = parsed
    if not raw_items:
        for line in body.splitlines():
            line = line.strip().rstrip(",")
            if not line:
                continue
            try:
                raw_items.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    tools = {}
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        spec = _tool_spec(fn)
        if spec is not None:
            tools[spec.name] = spec
    return tools


def _section(text: str, header: str) -> str:
    start = text.find(header)
    if start < 0:
        return ""
    rest = text[start + len(header):]
    if rest.startswith("\n"):
        rest = rest[1:]
    end = len(rest)
    for other in _HEADERS:
        if other == header:
            continue
        index = rest.find("\n" + other)
        if index >= 0:
            end = min(end, index)
    return rest[:end].strip()


def _bounded(text: str, start: int, end: int) -> bool:
    before = text[start - 1] if start else ""
    after = text[end] if end < len(text) else ""
    return not before.isalnum() and not after.isalnum()


def _phrase_hits(text: str, phrases: list[str]) -> list[str]:
    hits = []
    occupied = bytearray(len(text))
    for phrase in sorted({item for item in phrases if len(item) >= 2}, key=len, reverse=True):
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


def _messages(text: str) -> list[tuple[str, str]]:
    matches = list(_MSG.finditer(text))
    out = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = re.sub(r"<\|im_end\|>\s*$", "", text[start:end])
        out.append((match.group(1), body))
    return out


def _speech_main(turn: str) -> list[str]:
    mains = []
    for block in _SPEECH.findall(turn):
        main = _MAIN.search(block)
        if main and main.group(1).strip():
            mains.append(main.group(1).strip())
    return mains


def _user_utterance(turn: str) -> str:
    plain = _SPEECH.sub(" ", turn)
    plain = _RESPONSE.sub(" ", plain)
    plain = plain.strip()
    parts = ([plain] if plain else []) + _speech_main(turn)
    return "\n".join(parts)


def _parse_params(value) -> list[str] | None:
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return []
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = raw
    if isinstance(parsed, list) and all(isinstance(item, str) for item in parsed):
        return parsed
    if isinstance(parsed, str) and parsed:
        return [parsed]
    return None


def _parse_calls(text: str) -> tuple[list[tuple[str | None, dict | None]], bool]:
    text = _THINK.sub("", text)
    calls = []
    uncertain = False
    for match in _TOOL_CALL.finditer(text):
        body = match.group(1).strip()
        if body.startswith("<function="):
            function = _FUNC.search(body)
            if not function:
                uncertain = True
                calls.append((None, None))
                continue
            name, inner = function.group(1), function.group(2)
            args = {}
            for key, raw in _PARAM.findall(inner):
                args[key.strip()] = raw.strip("\n").strip()
            calls.append((name, args))
            continue
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            uncertain = True
            calls.append((None, None))
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            uncertain = True
            calls.append((None, None))
            continue
        args = obj.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if not isinstance(args, dict):
            args = {}
        calls.append((obj["name"].strip(), args))
    return calls, uncertain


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


def _number_values(param: ParamSpec, blob: str) -> set[str] | None:
    if param.type_name not in {"integer", "number"}:
        return None
    found = set()
    for match in _NUMBER.finditer(blob):
        raw = match.group(1)
        if param.type_name == "integer":
            if not re.fullmatch(r"-?\d+", raw):
                continue
            number = int(raw)
            text = str(number)
        else:
            number = float(raw)
            text = str(int(number)) if number.is_integer() and re.fullmatch(r"-?\d+", raw) else str(number)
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


def _profile_values(param: ParamSpec, blob: str, profile: dict[str, str], fmt: str | None) -> set[str] | None:
    if fmt or param.enum or param.xref or param.type_name not in {None, "string"}:
        return None
    folded = blob.casefold()
    found = set()
    for value in profile.values():
        if _value_in_text(folded, value):
            found.add(value)
    for cue, key in _PROFILE_CUES:
        if key in profile and _phrase_hits(folded, [cue.casefold()]):
            found.add(profile[key])
    return found


def _quote_values(param: ParamSpec, blob: str, fmt: str | None) -> set[str] | None:
    if fmt or param.enum or param.xref or param.type_name not in {None, "string"}:
        return None
    spans = [piece for match in _QUOTE.finditer(blob) for piece in match.groups() if piece]
    if len(spans) == 1:
        return {spans[0]}
    if len(spans) > 1:
        return set(spans)
    return set()


def _entity_lists(result):
    if isinstance(result, list) and result and all(isinstance(item, dict) for item in result):
        yield result
        return
    if not isinstance(result, dict):
        return
    lists = [
        value for value in result.values()
        if isinstance(value, list) and value and all(isinstance(item, dict) for item in value)
    ]
    if lists:
        for items in lists:
            yield items
        return
    if "id" in result:
        yield [result]


def _entity_id(entity: dict, field_name: str):
    if "id" in entity and isinstance(entity["id"], (str, int)) and not isinstance(entity["id"], bool):
        return entity["id"]
    keys = [key for key in entity if key == field_name or key.endswith("_id")]
    if len(keys) == 1 and isinstance(entity[keys[0]], (str, int)) and not isinstance(entity[keys[0]], bool):
        return entity[keys[0]]
    return None


def _xref_values(param: ParamSpec, blob: str, tools: dict[str, ToolSpec], results) -> set[str] | None:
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
            if len(usable) == 1:
                found.add(str(usable[0][1]))
                continue
            for entity, identity in usable:
                for key, value in entity.items():
                    if isinstance(value, str) and value.strip() and _value_in_text(folded, value):
                        found.add(str(identity))
                        break
    return found


def _history_values(param: ParamSpec, tool_name: str, prior) -> set[str]:
    found = set()
    for name, args in prior:
        if name != tool_name or not isinstance(args, dict) or param.name not in args:
            continue
        raw = args[param.name]
        if isinstance(raw, (dict, list)) or raw is None or isinstance(raw, bool):
            continue
        text = str(raw).strip()
        if text:
            found.add(text)
    return found


def _candidates(param: ParamSpec, tool_name: str, blob: str, profile, table, tools, results, prior) -> tuple[set[str], bool]:
    found: set[str] = set()
    ambiguous = False
    fmt = _temporal_format(param)
    if param.enum:
        found |= _enum_values(param, blob)
    if fmt:
        values, time_ambiguous = _temporal_values(param, blob, table)
        found |= values
        ambiguous = ambiguous or time_ambiguous
    xref = _xref_values(param, blob, tools, results)
    if xref is not None:
        found |= xref
    numbers = _number_values(param, blob)
    if numbers is not None and not fmt:
        found |= numbers
    profile_values = _profile_values(param, blob, profile, fmt)
    if profile_values is not None:
        found |= profile_values
    quotes = _quote_values(param, blob, fmt)
    if quotes is not None:
        found |= quotes
    found |= _history_values(param, tool_name, prior)
    return {value for value in found if value}, ambiguous


def _row_text(row: dict) -> str:
    segments = row.get("segments")
    if not isinstance(segments, list):
        raise ValueError("segments")
    parts = []
    for segment in segments:
        if not isinstance(segment, (list, tuple)) or not segment or not isinstance(segment[0], str):
            raise ValueError("segment")
        parts.append(segment[0])
    return "".join(parts)


def _one_line(text: str, limit: int = 180) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


@dataclass
class _Parsed:
    tools: dict[str, ToolSpec]
    profile: dict[str, str]
    table: TimeTable
    user_blob: str
    prior: list[tuple[str, dict]]
    results: list[tuple[str, object]]
    label_calls: list[tuple[str | None, dict | None]]
    uncertain: bool


def _asks(parsed: _Parsed):
    asks = []
    for index, (name, args) in enumerate(parsed.label_calls):
        if name != ASK_TOOL or not isinstance(args, dict):
            continue
        tool_name = args.get("tool_name")
        tool_name = tool_name.strip() if isinstance(tool_name, str) else None
        params = _parse_params(args.get("params"))
        asks.append((index, tool_name, params))
    return asks


def _exact_candidate_count(values: set[str], ambiguous: bool, exact: int) -> bool:
    return not ambiguous and len(values) == exact


def _param_derivable(spec, tool_name: str, parsed, config: AskGate) -> bool:
    if spec is None:
        return False
    values, ambiguous = _candidates(
        spec, tool_name, parsed.user_blob, parsed.profile, parsed.table,
        parsed.tools, parsed.results, parsed.prior,
    )
    return _exact_candidate_count(values, ambiguous, config.derivable_candidates)


def judge_text(text: str, config: AskGate | None = None) -> Verdict:
    config = config or AskGate()
    parsed = _parse_row(text)
    if parsed is None:
        return Verdict((), "", False, True)
    asks = _asks(parsed)
    flagged = parsed.uncertain or any(tool_name is None or params is None for _i, tool_name, params in asks)
    multi = any(isinstance(params, list) and len(params) > 1 for _i, _tool, params in asks)
    if not asks:
        return Verdict((), "", False, flagged)
    reasons = []
    notes = []
    tool_names = []
    param_names = []
    ask_at = [index for index, (name, _args) in enumerate(parsed.label_calls) if name == ASK_TOOL]
    last = len(parsed.label_calls) - 1
    if not parsed.uncertain and ask_at != [last]:
        reasons.append("ask_not_last")
    if not config.enabled:
        summary = _one_line("disabled " + " ".join(tool or "-" for _i, tool, _p in asks))
        return Verdict((), summary, multi, flagged)
    for _index, tool_name, params in asks:
        if tool_name:
            tool_names.append(tool_name)
        if isinstance(params, list):
            param_names.extend(params)
        if tool_name is None or params is None:
            continue
        if isinstance(params, list) and not config.ask_all_required and ask_count_rejected(params, allow_multi=config.allow_multi):
            reasons.append("ask_one_param")
        tool = parsed.tools.get(tool_name) if tool_name else None
        if tool is None:
            reasons.append("ask_unknown_tool")
            continue
        if any(name not in tool.askable for name in params):
            reasons.append("ask_optional_param")
        for name in params:
            spec = tool.params.get(name)
            if spec is None:
                continue
            values, ambiguous = _candidates(
                spec, tool_name, parsed.user_blob, parsed.profile, parsed.table,
                parsed.tools, parsed.results, parsed.prior,
            )
            if _exact_candidate_count(values, ambiguous, config.derivable_candidates):
                shown = next(iter(values))
                notes.append(f"candidate {name}={shown}")
                reasons.append("ask_derivable")
                break
        if config.ask_all_required and isinstance(params, list):
            derivable = {
                name for name in tool.askable
                if _param_derivable(tool.params.get(name), tool_name, parsed, config)
            }
            needed, groups = underivable_target(tool.ask_schema, derivable)
            if ask_shape_rejected(params, needed, ask_all_required=True, groups=groups):
                reasons.append("ask_incomplete")
    ordered = tuple(reason for reason in REASON_ORDER if reason in reasons)
    summary = _one_line(
        f"{','.join(ordered)} {','.join(tool_names) or '-'} {','.join(param_names)} {' '.join(notes)}"
    )
    return Verdict(ordered, summary, multi, flagged)


def _same_report_target(source: Path, dest: Path) -> bool:
    if source.exists() and dest.exists():
        return os.path.samefile(source, dest)
    return os.path.realpath(source) == os.path.realpath(dest)


def _keep(row_id: str, split: str, seed: int, frac: float) -> bool:
    if split == "all":
        return True
    held = row_in_holdout(row_id, seed, frac)
    return held if split == "holdout" else not held


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Block ask labels that are derivable or not required.")
    parser.add_argument("--input", required=True, help="SFT jsonl path")
    parser.add_argument("--out", required=True, help="report json path")
    parser.add_argument("--examples", type=int, required=True, help="how many blocked examples to keep")
    parser.add_argument("--seed", type=int, default=70)
    parser.add_argument("--split", choices=("all", "holdout", "rest"), default="all")
    parser.add_argument("--holdout-frac", type=float, default=0.2)
    parser.add_argument("--gate", choices=("on", "off"), help="on blocks rows; off is the default and blocks none")
    parser.add_argument("--enabled", action="store_true", help="turn the gate on; same as --gate on")
    parser.add_argument("--allow-multi", action="store_true",
                        help="refused until the inference prompt supports more than one parameter name")
    parser.add_argument("--ask-all-required", action="store_true",
                        help="ask every missing underivable required parameter; default off")
    parser.add_argument("--derivable-candidates", type=int, default=1,
                        help="block when a parameter has exactly this many candidates (default 1)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.examples < 0:
        print("examples must be >= 0", file=sys.stderr)
        return 2
    if args.derivable_candidates < 1:
        print("derivable-candidates must be >= 1", file=sys.stderr)
        return 2
    if not 0.0 <= args.holdout_frac <= 1.0:
        print("holdout-frac must be between 0 and 1", file=sys.stderr)
        return 2
    if args.gate == "off" and args.enabled:
        print("--gate off conflicts with --enabled", file=sys.stderr)
        return 2
    if args.allow_multi:
        print("--allow-multi is refused until the inference prompt supports more than one parameter name",
              file=sys.stderr)
        return 2
    source = Path(args.input)
    dest = Path(args.out)
    if _same_report_target(source, dest):
        print("--out is the same file as --input", file=sys.stderr)
        return 2
    if not source.is_file():
        print("input not found", file=sys.stderr)
        return 2
    config = AskGate(
        enabled=args.enabled or args.gate == "on",
        allow_multi=args.allow_multi,
        ask_all_required=args.ask_all_required,
        derivable_candidates=args.derivable_candidates,
    )
    report = build_report(
        source, config, split=args.split, holdout_frac=args.holdout_frac,
        seed=args.seed, examples=args.examples,
    )
    try:
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        print("cannot write report", file=sys.stderr)
        return 1
    print(f"total={report['total']} blocked={report['blocked']} out={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
