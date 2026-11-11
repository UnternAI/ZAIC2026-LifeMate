from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from dataclasses import dataclass
from dataclasses import field
from typing import Iterable
from typing import Iterator
from typing import Mapping
from typing import Sequence
from typing import TextIO


GATE_NAME = "gate_commit"


_BLOCK_ORDER = ("stop_before_commit", "optional_no_source")
_FLAG_ORDER = ("optional_borderline", "multi_task_flag")


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def word_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", norm(text))


def holdout_unit(row_id: str, seed: int) -> float:

    digest = hashlib.sha256(f"{seed}\n{row_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def in_holdout(row_id: str, seed: int, frac: float) -> bool:
    return holdout_unit(row_id, seed) < frac


@dataclass(frozen=True)
class GateCommitConfig:
    enabled: bool = False
    seed: int = 70
    holdout_frac: float = 0.2
    split: str = "all"
    examples: int = 5
    prepare_keywords: tuple[str, ...] = DEFAULT_PREPARE_KEYWORDS
    commit_keywords: tuple[str, ...] = DEFAULT_COMMIT_KEYWORDS
    finish_phrases: tuple[str, ...] = DEFAULT_FINISH_PHRASES
    prepare_only_phrases: tuple[str, ...] = DEFAULT_PREPARE_ONLY_PHRASES
    clause_markers: tuple[str, ...] = DEFAULT_CLAUSE_MARKERS
    failure_statuses: tuple[str, ...] = DEFAULT_FAILURE_STATUSES
    true_words: tuple[str, ...] = DEFAULT_TRUE_WORDS
    false_words: tuple[str, ...] = DEFAULT_FALSE_WORDS
    number_words: tuple[tuple[str, int], ...] = DEFAULT_NUMBER_WORDS
    overlap_flag_above: float = 0.0
    overlap_flag_below: float = 1.0

    def number_map(self) -> dict[str, int]:
        return {norm(word): digit for word, digit in self.number_words}


@dataclass(frozen=True)
class ParamSpec:
    name: str
    required: bool
    in_one_of: bool
    schema: Mapping[str, object]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    kind: str
    role: str
    params: Mapping[str, ParamSpec]

    @property
    def app(self) -> str:
        return self.name.split(".", 1)[0]


@dataclass(frozen=True)
class CallEvent:
    name: str
    arguments: Mapping[str, str]
    response: str | None
    in_label: bool


@dataclass(frozen=True)
class RowDecision:
    row_id: str
    blocked: tuple[str, ...] = ()
    flagged: tuple[str, ...] = ()
    summaries: Mapping[str, str] = field(default_factory=dict)
    skipped: bool = False


def _phrase_in(text: str, phrase: str) -> bool:
    text_n = norm(text)
    phrase_n = norm(phrase).strip()
    if not phrase_n:
        return False
    if " " in phrase_n:
        return phrase_n in text_n
    return phrase_n in set(word_tokens(text_n))


def _keyword_in(blob: str, keyword: str) -> bool:
    return _phrase_in(blob, keyword)


def write_role(name: str, description: str, config: GateCommitConfig) -> str:
    blob = f"{name}\n{description}"
    commit = any(_keyword_in(blob, word) for word in config.commit_keywords)
    prepare = any(_keyword_in(blob, word) for word in config.prepare_keywords)
    if commit:
        return "commit"
    if prepare:
        return "prepare"
    return "other"


def _one_of_names(parameters: Mapping[str, object]) -> set[str]:
    grouped: set[str] = set()
    raw = parameters.get("x-one-of")
    if not isinstance(raw, list):
        return grouped
    for group in raw:
        if isinstance(group, list):
            grouped.update(str(item) for item in group)
    return grouped


def parse_catalog(system: str, config: GateCommitConfig) -> tuple[ToolSpec, ...]:
    match = re.search(r"<tools>(.*?)</tools>", system, re.S)
    if not match:
        return ()
    tools: list[ToolSpec] = []
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        function = obj.get("function") if isinstance(obj, dict) else None
        if not isinstance(function, dict) or not isinstance(function.get("name"), str):
            continue
        name = function["name"]
        description = (
            function.get("description")
            if isinstance(function.get("description"), str)
            else ""
        )
        parameters = (
            function.get("parameters")
            if isinstance(function.get("parameters"), dict)
            else {}
        )
        properties = (
            parameters.get("properties")
            if isinstance(parameters.get("properties"), dict)
            else {}
        )
        required_raw = (
            parameters.get("required")
            if isinstance(parameters.get("required"), list)
            else []
        )
        required = {str(item) for item in required_raw}
        grouped = _one_of_names(parameters)
        params: dict[str, ParamSpec] = {}
        for key, schema in properties.items():
            if not isinstance(schema, dict):
                schema = {}
            params[str(key)] = ParamSpec(
                name=str(key),
                required=str(key) in required,
                in_one_of=str(key) in grouped,
                schema=schema,
            )
        kind = tool_kind(name, description)
        role = write_role(name, description, config) if kind == "write" else "other"
        tools.append(
            ToolSpec(
                name=name, description=description, kind=kind, role=role, params=params
            )
        )
    return tuple(tools)


def parse_responses(body: str) -> list[str]:
    return [
        match.group(1).strip()
        for match in re.finditer(r"<tool_response>(.*?)</tool_response>", body, re.S)
    ]


def user_visible(body: str) -> str:
    parts: list[str] = []

    def grab(match: re.Match[str]) -> str:
        kept: list[str] = []
        for line in match.group(1).splitlines():
            stripped = line.strip()
            lowered = stripped.casefold()
            if lowered.startswith("main:") or lowered.startswith("diff:"):
                kept.append(stripped.split(":", 1)[1])
        parts.append("\n".join(kept))
        return " "

    rest = re.sub(r"<user_speech\b[^>]*>(.*?)</user_speech>", grab, body, flags=re.S)
    rest = re.sub(r"<tool_response>.*?</tool_response>", " ", rest, flags=re.S)
    parts.append(rest)
    return "\n".join(parts)


def context_text(system: str) -> str:
    stripped = re.sub(r"<tools>.*?</tools>", "\n", system, flags=re.S)
    pattern = "|".join(re.escape(heading) for heading in _HEADINGS)
    matches = list(re.finditer(pattern, stripped))
    chunks: list[str] = []
    for index, match in enumerate(matches):
        if match.group(0) not in _CONTEXT_HEADINGS:
            continue
        end = matches[index + 1].start() if index + 1 < len(matches) else len(stripped)
        chunks.append(stripped[match.end() : end])
    return "\n".join(chunks)


def split_messages(text: str) -> list[tuple[str, str]]:
    messages: list[tuple[str, str]] = []
    for part in text.split("<|im_start|>")[1:]:
        if "\n" in part:
            head, body = part.split("\n", 1)
        else:
            head, body = part, ""
        role = head.strip().split()[0] if head.strip() else ""
        if "<|im_end|>" in body:
            body = body.split("<|im_end|>", 1)[0]
        messages.append((role, body))
    return messages


def row_text(row: Mapping[str, object]) -> str:
    segments = row.get("segments")
    if not isinstance(segments, list):
        return ""
    parts: list[str] = []
    for segment in segments:
        if isinstance(segment, str):
            parts.append(segment)
        elif isinstance(segment, (list, tuple)) and segment:
            parts.append(str(segment[0]))
    return "".join(parts)


def _pair_events(
    messages: Sequence[tuple[str, str]], label_index: int
) -> list[CallEvent]:
    events: list[CallEvent] = []
    index = 0
    while index < len(messages):
        role, body = messages[index]
        if role != "assistant":
            index += 1
            continue
        calls = parse_calls(body)
        responses: list[str] = []
        if index + 1 < len(messages) and messages[index + 1][0] == "user":
            responses = parse_responses(messages[index + 1][1])
        in_label = index == label_index
        for call_index, (name, arguments) in enumerate(calls):
            response = responses[call_index] if call_index < len(responses) else None
            events.append(
                CallEvent(
                    name=name, arguments=arguments, response=response, in_label=in_label
                )
            )
        index += 1
    return events


def call_succeeded(payload: str | None, config: GateCommitConfig) -> bool:
    if not payload:
        return False
    try:
        data = json.loads(payload)
    except json.JSONDecodeError:
        return False
    if not isinstance(data, dict):
        return False
    if data.get("ok") is False or data.get("success") is False:
        return False
    status = data.get("status")
    failures = {norm(item) for item in config.failure_statuses}
    if isinstance(status, str) and norm(status) in failures:
        return False
    error = data.get("error")
    if error is True:
        return False
    if isinstance(error, str) and error.strip():
        return False
    return True


def asked_to_finish(text: str, config: GateCommitConfig) -> bool:
    reduced = norm(text)
    for phrase in sorted(
        (norm(item) for item in config.prepare_only_phrases), key=len, reverse=True
    ):
        if phrase:
            reduced = reduced.replace(phrase, " ")
    return any(_phrase_in(reduced, phrase) for phrase in config.finish_phrases)


def _scale_kind(token: str, last: int | None) -> str | None:
    if token in _TENS or (token == "muoi" and last is not None and last >= 2):
        return "tens"
    if token in _TEN or token == "muoi":
        return "ten"
    if token in _HUNDRED:
        return "hundred"
    if token in _THOUSAND:
        return "thousand"
    if token in _MILLION:
        return "million"
    if token in _SKIP_SCALE:
        return "skip"
    return None


def _number_vocab(units: Mapping[str, int]) -> set[str]:
    return (
        set(units)
        | _TENS
        | _TEN
        | _HUNDRED
        | _THOUSAND
        | _MILLION
        | _SKIP_SCALE
        | {"muoi"}
    )


def implied_numbers(tokens: Sequence[str], units: Mapping[str, int]) -> set[str]:
    vocab = _number_vocab(units)
    found: set[str] = set()
    index = 0
    while index < len(tokens):
        if tokens[index] not in vocab:
            index += 1
            continue
        end = index + 1
        while end < len(tokens) and tokens[end] in vocab:
            end += 1
        span = list(tokens[index:end])
        if span and all(token in units for token in span):
            digits = "".join(str(units[token]) for token in span)
            found.add(digits)
            found.add(str(int(digits)))
        else:
            value = _vn_int(span, units)
            if value is not None and value >= 0:
                found.add(str(value))
        index = end
    for token in tokens:
        if token.isdigit():
            found.add(token)
            found.add(str(int(token)))
    return found


@dataclass(frozen=True)
class SourceIndex:
    tokens: frozenset[str]
    numbers: frozenset[str]


def build_source(chunks: Iterable[str], config: GateCommitConfig) -> SourceIndex:
    tokens = word_tokens("\n".join(chunks))
    units = config.number_map()
    return SourceIndex(
        tokens=frozenset(tokens), numbers=frozenset(implied_numbers(tokens, units))
    )


def _token_covered(token: str, source: SourceIndex) -> bool:
    if token in source.tokens:
        return True
    if token.isdigit() and (
        token in source.numbers or str(int(token)) in source.numbers
    ):
        return True
    return False


def _enum_implication(
    value: str, schema: Mapping[str, object], source: SourceIndex
) -> str:
    enums = schema.get("enum")
    if not isinstance(enums, list) or not enums:
        return "no"
    names = [norm(str(item)) for item in enums]
    target = norm(value)
    if target not in names:
        return "no"
    description = (
        schema.get("description") if isinstance(schema.get("description"), str) else ""
    )
    desc_tokens = word_tokens(description)
    name_set = set(names)
    hits: list[str] = []
    for name in names:
        indexes = [index for index, token in enumerate(desc_tokens) if token == name]
        window: set[str] = set()
        for index in indexes:
            for token in desc_tokens[index + 1 : index + 6]:
                if token in name_set:
                    break
                window.add(token)
        if window & source.tokens:
            hits.append(name)
    if target in hits and len(hits) == 1:
        return "unique"
    if target in hits:
        return "ambiguous"
    return "no"


def _boolean_sense(value: str, schema: Mapping[str, object]) -> str | None:
    if schema.get("type") != "boolean":
        return None
    token = norm(value).strip()
    if token in {"true", "1", "yes"}:
        return "true"
    if token in {"false", "0", "no"}:
        return "false"
    return None


def source_status(
    value: str,
    schema: Mapping[str, object],
    source: SourceIndex,
    config: GateCommitConfig,
) -> str:
    tokens = word_tokens(value)
    if not tokens:
        return "sourced"
    if all(_token_covered(token, source) for token in tokens):
        return "sourced"
    implication = _enum_implication(value, schema, source)
    if implication == "unique":
        return "sourced"
    if implication == "ambiguous":
        return "borderline"
    sense = _boolean_sense(value, schema)
    if sense == "true" and any(
        norm(word) in source.tokens for word in config.true_words
    ):
        return "sourced"
    if sense == "false" and any(
        norm(word) in source.tokens for word in config.false_words
    ):
        return "sourced"
    matched = sum(1 for token in tokens if _token_covered(token, source))
    ratio = matched / len(tokens)
    if config.overlap_flag_above < ratio < config.overlap_flag_below:
        return "borderline"
    return "missing"


def _stop_summary(
    events: Sequence[CallEvent],
    tools: Mapping[str, ToolSpec],
    user_text: str,
    config: GateCommitConfig,
) -> str | None:
    if any(event.in_label for event in events):
        return None
    if not asked_to_finish(user_text, config):
        return None
    commits: dict[str, list[ToolSpec]] = {}
    for tool in tools.values():
        if tool.kind == "write" and tool.role == "commit":
            commits.setdefault(tool.app, []).append(tool)
    pieces: list[str] = []
    for index, event in enumerate(events):
        tool = tools.get(event.name)
        if tool is None or tool.kind != "write" or tool.role != "prepare":
            continue
        if not call_succeeded(event.response, config):
            continue
        commit_tools = commits.get(tool.app) or []
        if not commit_tools:
            continue
        commit_names = {item.name for item in commit_tools}
        if any(later.name in commit_names for later in events[index + 1 :]):
            continue
        pieces.append(f"prepare={event.name} missing={commit_tools[0].name}")
    if not pieces:
        return None
    return "; ".join(pieces)


def _optional_summaries(
    events: Sequence[CallEvent],
    tools: Mapping[str, ToolSpec],
    source: SourceIndex,
    config: GateCommitConfig,
) -> tuple[str | None, str | None]:
    blocked: list[str] = []
    flagged: list[str] = []
    for event in events:
        if not event.in_label:
            continue
        tool = tools.get(event.name)
        if tool is None:
            continue
        for key, raw in event.arguments.items():
            param = tool.params.get(key)
            if param is None or param.required or not str(raw).strip():
                continue
            status = source_status(raw, param.schema, source, config)
            label = f"{event.name}.{key}"
            if param.in_one_of:
                if status != "sourced":
                    flagged.append(label)
                continue
            if status == "missing":
                blocked.append(label)
            elif status == "borderline":
                flagged.append(label)
    return (", ".join(blocked) or None, ", ".join(flagged) or None)


def _request_index(messages: Sequence[tuple[str, str]], label_index: int) -> int | None:
    for index in range(label_index - 1, -1, -1):
        role, body = messages[index]
        if role != "user":
            continue
        if user_visible(body).strip():
            return index
    return None


def _task_count(
    messages: Sequence[tuple[str, str]],
    start: int,
    label_index: int,
    tools: Mapping[str, ToolSpec],
) -> int:
    writes = 0
    asks = 0
    for index in range(start + 1, label_index + 1):
        role, body = messages[index]
        if role != "assistant":
            continue
        for name, _arguments in parse_calls(body):
            tool = tools.get(name)
            if tool is None:
                continue
            if tool.kind == "write":
                writes += 1
            elif tool.kind == "ask":
                asks += 1
    return writes + (1 if asks else 0)


def split_clauses(text: str, markers: Sequence[str]) -> list[str]:
    cleaned = norm(text)
    ordered = sorted(
        {norm(marker).strip() for marker in markers if norm(marker).strip()},
        key=len,
        reverse=True,
    )
    if not ordered:
        parts = [cleaned.strip()]
    else:
        pattern = "|".join(re.escape(marker) for marker in ordered)
        parts = re.split(rf"(?:^|\s)(?:{pattern})(?:\s|$)", cleaned)
    return [part.strip() for part in parts if part.strip()]


def _multi_task_summary(
    messages: Sequence[tuple[str, str]],
    label_index: int,
    tools: Mapping[str, ToolSpec],
    config: GateCommitConfig,
) -> str | None:
    request_at = _request_index(messages, label_index)
    if request_at is None:
        return None
    clauses = split_clauses(
        user_visible(messages[request_at][1]), config.clause_markers
    )
    if len(clauses) < 2:
        return None
    tasks = _task_count(messages, request_at, label_index, tools)
    if tasks == len(clauses):
        return None
    return f"clauses={len(clauses)} tasks={tasks}"


def _user_and_results(
    messages: Sequence[tuple[str, str]], label_index: int
) -> tuple[str, list[str]]:
    user_parts: list[str] = []
    results: list[str] = []
    for index, (role, body) in enumerate(messages):
        if role != "user":
            continue
        user_parts.append(user_visible(body))
        if index < label_index:
            results.extend(parse_responses(body))
    return "\n".join(user_parts), results


def evaluate_messages(
    row_id: str, messages: Sequence[tuple[str, str]], config: GateCommitConfig
) -> RowDecision:
    label_index = None
    for index, (role, _body) in enumerate(messages):
        if role == "assistant":
            label_index = index
    if label_index is None:
        return RowDecision(row_id=row_id, skipped=True)
    system = "\n".join(body for role, body in messages if role == "system")
    tools = {tool.name: tool for tool in parse_catalog(system, config)}
    if not config.enabled:
        return RowDecision(row_id=row_id)
    events = _pair_events(messages, label_index)
    user_text, results = _user_and_results(messages, label_index)
    request_at = _request_index(messages, label_index)
    finish_text = (
        user_visible(messages[request_at][1]) if request_at is not None else ""
    )
    source = build_source([user_text, context_text(system), *results], config)
    summaries: dict[str, str] = {}
    blocked: list[str] = []
    flagged: list[str] = []
    stop = _stop_summary(events, tools, finish_text, config)
    if stop:
        blocked.append("stop_before_commit")
        summaries["stop_before_commit"] = stop
    missing, borderline = _optional_summaries(events, tools, source, config)
    if missing:
        blocked.append("optional_no_source")
        summaries["optional_no_source"] = missing
    if borderline:
        flagged.append("optional_borderline")
        summaries["optional_borderline"] = borderline
    multi = _multi_task_summary(messages, label_index, tools, config)
    if multi:
        flagged.append("multi_task_flag")
        summaries["multi_task_flag"] = multi
    return RowDecision(
        row_id=row_id,
        blocked=tuple(blocked),
        flagged=tuple(flagged),
        summaries=summaries,
    )


def evaluate_row(row: Mapping[str, object], config: GateCommitConfig) -> RowDecision:
    row_id = row.get("id")
    if not isinstance(row_id, str) or not row_id:
        return RowDecision(row_id="", skipped=True)
    return evaluate_messages(row_id, split_messages(row_text(row)), config)


def row_selected(row_id: str, config: GateCommitConfig) -> bool:
    if config.split == "all":
        return True
    held = in_holdout(row_id, config.seed, config.holdout_frac)
    if config.split == "holdout":
        return held
    if config.split == "rest":
        return not held
    raise ValueError(f"unknown split {config.split}")


def _one_line(text: str) -> str:
    line = " ".join(text.split())
    if len(line) > 180:
        return line[:180]
    return line


def iter_rows(path: str) -> Iterator[tuple[Mapping[str, object] | None, int]]:
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                yield None, line_no
                continue
            if isinstance(row, dict):
                yield row, line_no
            else:
                yield None, line_no


def run_path(
    path: str, config: GateCommitConfig, err: TextIO | None = None
) -> dict[str, object]:
    decisions: list[RowDecision] = []
    skipped = 0
    sink = err if err is not None else sys.stderr
    for row, line_no in iter_rows(path):
        if row is None:
            skipped += 1
            print(f"skipped line {line_no}", file=sink)
            continue
        row_id = row.get("id")
        if isinstance(row_id, str) and row_id and not row_selected(row_id, config):
            continue
        decisions.append(evaluate_row(row, config))
    return build_report(decisions, config, skipped)


def _csv(value: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    items = tuple(part.strip() for part in value.split(",") if part.strip())
    return items


def _number_words(value: str | None) -> tuple[tuple[str, int], ...]:
    if value is None:
        return DEFAULT_NUMBER_WORDS
    pairs: list[tuple[str, int]] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        word, digit = part.split(":", 1)
        pairs.append((word.strip(), int(digit.strip())))
    return tuple(pairs)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rule gate for prepare-then-commit and unsourced optional parameters."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--examples", type=int, required=True)
    parser.add_argument("--seed", type=int, default=70)
    parser.add_argument("--split", choices=("all", "holdout", "rest"), default="all")
    parser.add_argument("--holdout-frac", type=float, default=0.2)
    parser.add_argument(
        "--enabled", action="store_true", help="Turn the gate on (default: off)."
    )
    parser.add_argument(
        "--disabled",
        action="store_true",
        help="Accepted alias; the gate is off by default and this flag is a no-op.",
    )
    parser.add_argument("--prepare-keywords")
    parser.add_argument("--commit-keywords")
    parser.add_argument("--finish-phrases")
    parser.add_argument("--prepare-only-phrases")
    parser.add_argument("--clause-markers")
    parser.add_argument("--failure-statuses")
    parser.add_argument("--true-words")
    parser.add_argument("--false-words")
    parser.add_argument(
        "--number-words",
        help="Comma pairs word:digit. Replaces the default digit list.",
    )
    parser.add_argument("--overlap-flag-above", type=float, default=0.0)
    parser.add_argument("--overlap-flag-below", type=float, default=1.0)
    args = parser.parse_args(argv)
    if args.examples < 0:
        parser.error("--examples must be >= 0")
    if not 0 <= args.holdout_frac <= 1:
        parser.error("--holdout-frac must be between 0 and 1")
    if not 0 <= args.overlap_flag_above <= args.overlap_flag_below <= 1:
        parser.error("--overlap-flag-above/below must satisfy 0 <= above <= below <= 1")
    return args


def paths_resolve_same(input_path: str, out_path: str) -> bool:

    input_abs = os.path.abspath(input_path)
    out_abs = os.path.abspath(out_path)
    try:
        if os.path.exists(input_abs) and os.path.exists(out_abs):
            return os.path.samefile(input_abs, out_abs)
    except OSError:
        pass
    return os.path.realpath(input_abs) == os.path.realpath(out_abs)


def config_from_args(args: argparse.Namespace) -> GateCommitConfig:
    return GateCommitConfig(
        enabled=bool(args.enabled),
        seed=args.seed,
        holdout_frac=args.holdout_frac,
        split=args.split,
        examples=args.examples,
        prepare_keywords=_csv(args.prepare_keywords, DEFAULT_PREPARE_KEYWORDS),
        commit_keywords=_csv(args.commit_keywords, DEFAULT_COMMIT_KEYWORDS),
        finish_phrases=_csv(args.finish_phrases, DEFAULT_FINISH_PHRASES),
        prepare_only_phrases=_csv(
            args.prepare_only_phrases, DEFAULT_PREPARE_ONLY_PHRASES
        ),
        clause_markers=_csv(args.clause_markers, DEFAULT_CLAUSE_MARKERS),
        failure_statuses=_csv(args.failure_statuses, DEFAULT_FAILURE_STATUSES),
        true_words=_csv(args.true_words, DEFAULT_TRUE_WORDS),
        false_words=_csv(args.false_words, DEFAULT_FALSE_WORDS),
        number_words=_number_words(args.number_words),
        overlap_flag_above=args.overlap_flag_above,
        overlap_flag_below=args.overlap_flag_below,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if paths_resolve_same(args.input, args.out):
        print(
            "error: --out must not resolve to the same file as --input", file=sys.stderr
        )
        return 1
    config = config_from_args(args)
    report = run_path(args.input, config)
    with open(args.out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(f"total={report['total']} blocked={report['blocked']} split={config.split}")
    return 0
