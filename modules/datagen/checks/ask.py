from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from modules.datagen.checks.ask_derivable import ParamSpec
from modules.datagen.checks.ask_derivable import TimeTable
from modules.datagen.checks.ask_derivable import _candidates
from modules.datagen.checks.ask_derivable import _param_derivable
from modules.datagen.checks.ask_derivable import param_spec as _param_spec
from modules.datagen.checks.ask_derivable import parse_profile
from modules.datagen.checks.ask_derivable import parse_time
from modules.datagen.checks.ask_shape import ask_count_rejected
from modules.datagen.checks.ask_shape import ask_shape_rejected
from modules.datagen.checks.ask_shape import askable_names
from modules.datagen.checks.ask_shape import underivable_target

ASK_ALL_REQUIRED = False

ASK_TOOL = "sys.ask_missing_info"
GATE_NAME = "ask"
WARN_ONLY_REASONS = frozenset({"ask_optional_param", "ask_derivable"})


_FUNC = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.S)
_PARAM = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)
_THINK = re.compile(r"<think>.*?</think>", re.S)
_MSG = re.compile(r"<\|im_start\|>([A-Za-z0-9_]+)\n?")
_SPEECH = re.compile(r"<user_speech\b[^>]*>(.*?)</user_speech>", re.S)
_MAIN = re.compile(r"(?m)^main:\s*(.*)$")
_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


@dataclass(frozen=True)
class ToolSpec:
    name: str
    kind: str
    params: dict[str, ParamSpec]
    askable: frozenset[str]
    ask_schema: dict


@dataclass(frozen=True)
class AskGate:
    enabled: bool = False
    allow_multi: bool = False
    ask_all_required: bool = ASK_ALL_REQUIRED
    derivable_candidates: int = 1

    def __post_init__(self):
        if self.allow_multi:
            raise ValueError(
                "allow_multi is refused until the inference prompt supports more than one parameter name"
            )


@dataclass(frozen=True)
class Verdict:
    reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    summary: str
    multi_param: bool
    flagged: bool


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
    rest = text[start + len(header) :]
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


def _row_text(row: dict) -> str:
    segments = row.get("segments")
    if not isinstance(segments, list):
        raise ValueError("segments")
    parts = []
    for segment in segments:
        if (
            not isinstance(segment, (list, tuple))
            or not segment
            or not isinstance(segment[0], str)
        ):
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
    current_user: str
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


def judge_text(text: str, config: AskGate | None = None) -> Verdict:
    config = config or AskGate()
    parsed = _parse_row(text)
    if parsed is None:
        return Verdict((), (), "", False, True)
    asks = _asks(parsed)
    flagged = parsed.uncertain or any(
        tool_name is None or params is None for _i, tool_name, params in asks
    )
    multi = any(
        isinstance(params, list) and len(params) > 1 for _i, _tool, params in asks
    )
    if not asks:
        return Verdict((), (), "", False, flagged)
    reasons = []
    notes = []
    tool_names = []
    param_names = []
    ask_at = [
        index
        for index, (name, _args) in enumerate(parsed.label_calls)
        if name == ASK_TOOL
    ]
    last = len(parsed.label_calls) - 1
    if not parsed.uncertain and ask_at != [last]:
        reasons.append("ask_not_last")
    if not config.enabled:
        summary = _one_line(
            "disabled " + " ".join(tool or "-" for _i, tool, _p in asks)
        )
        return Verdict((), (), summary, multi, flagged)
    for _index, tool_name, params in asks:
        if tool_name:
            tool_names.append(tool_name)
        if isinstance(params, list):
            param_names.extend(params)
        if tool_name is None or params is None:
            continue
        if (
            isinstance(params, list)
            and not config.ask_all_required
            and ask_count_rejected(params, allow_multi=config.allow_multi)
        ):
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
                spec,
                parsed.current_user,
                parsed.profile,
                parsed.table,
                parsed.tools,
                parsed.results,
            )
            if _exact_candidate_count(values, ambiguous, config.derivable_candidates):
                shown = next(iter(values))
                notes.append(f"candidate {name}={shown}")
                reasons.append("ask_derivable")
                break
        if config.ask_all_required and isinstance(params, list):
            derivable = {
                name
                for name in tool.askable
                if _param_derivable(
                    tool.params.get(name),
                    parsed.current_user,
                    profile=parsed.profile,
                    table=parsed.table,
                    tools=parsed.tools,
                    results=parsed.results,
                    exact=config.derivable_candidates,
                )
            }
            needed, groups = underivable_target(tool.ask_schema, derivable)
            if ask_shape_rejected(params, needed, ask_all_required=True, groups=groups):
                reasons.append("ask_incomplete")
    ordered = tuple(reason for reason in REASON_ORDER if reason in reasons)
    blocking = tuple(r for r in ordered if r not in WARN_ONLY_REASONS)
    warnings = tuple(r for r in ordered if r in WARN_ONLY_REASONS)
    summary = _one_line(
        f"{','.join(ordered)} {','.join(tool_names) or '-'} {','.join(param_names)} {' '.join(notes)}"
    )
    return Verdict(blocking, warnings, summary, multi, flagged)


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
    parser = argparse.ArgumentParser(
        description="Block ask labels that are derivable or not required."
    )
    parser.add_argument("--input", required=True, help="SFT jsonl path")
    parser.add_argument("--out", required=True, help="report json path")
    parser.add_argument(
        "--examples", type=int, required=True, help="how many blocked examples to keep"
    )
    parser.add_argument("--seed", type=int, default=70)
    parser.add_argument("--split", choices=("all", "holdout", "rest"), default="all")
    parser.add_argument("--holdout-frac", type=float, default=0.2)
    parser.add_argument(
        "--gate",
        choices=("on", "off"),
        help="on blocks rows; off is the default and blocks none",
    )
    parser.add_argument(
        "--enabled", action="store_true", help="turn the gate on; same as --gate on"
    )
    parser.add_argument(
        "--allow-multi",
        action="store_true",
        help="refused until the inference prompt supports more than one parameter name",
    )
    parser.add_argument(
        "--ask-all-required",
        action="store_true",
        help="ask every missing underivable required parameter; default off",
    )
    parser.add_argument(
        "--derivable-candidates",
        type=int,
        default=1,
        help="block when a parameter has exactly this many candidates (default 1)",
    )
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
        print(
            "--allow-multi is refused until the inference prompt supports more than one parameter name",
            file=sys.stderr,
        )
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
        source,
        config,
        split=args.split,
        holdout_frac=args.holdout_frac,
        seed=args.seed,
        examples=args.examples,
    )
    try:
        Path(args.out).write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except OSError:
        print("cannot write report", file=sys.stderr)
        return 1
    line = f"total={report['total']} blocked={report['blocked']} out={args.out}"
    if config.enabled:
        line = f"total={report['total']} blocked={report['blocked']} warned={report['warned']} out={args.out}"
    print(line)
    return 0
