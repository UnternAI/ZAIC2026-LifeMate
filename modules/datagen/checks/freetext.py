from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from dataclasses import field
from fractions import Fraction
from pathlib import Path


GATE_NAME = "freetext_provenance"
CALIBRATED_RECALL_BLOCK = 0.6
CALIBRATED_RECALL_FLAG = 0.8
CALIBRATED_LENGTH_RATIO = 1.3
FLAG_REASONS = ("fuzzy_manual_read", "dropped_user_value")
HISTOGRAM_LABELS = tuple(
    f"{index / 10:.1f}-{(index + 1) / 10:.1f}" for index in range(10)
)


_TOKEN = re.compile(r"\w+")
_ASSISTANT_MARK = "<|im_start|>assistant\n"
_TURN = re.compile(
    r"<\|im_start\|>(system|user|assistant|tool)\n(.*?)<\|im_end\|>", re.S
)
_TOOLS = re.compile(r"<tools>\n(.*?)</tools>", re.S)
_FUNCTION = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.S)
_PARAMETER = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)

_TOOL_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)
_SPEECH_MAIN = re.compile(r"<user_speech\b[^>]*>\s*main: ([^\n]*)", re.S)


@dataclass(frozen=True)
class GateConfig:
    enabled: bool = False
    recall_block: float = CALIBRATED_RECALL_BLOCK
    recall_flag: float = CALIBRATED_RECALL_FLAG
    length_ratio: float = CALIBRATED_LENGTH_RATIO
    drop_recall_block: float = CALIBRATED_RECALL_BLOCK
    drop_recall_flag: float = CALIBRATED_RECALL_FLAG
    seed: int = 70
    holdout_frac: float = 0.2
    split: str = "all"
    examples: int = 5


@dataclass(frozen=True)
class FuzzyArg:
    tool: str
    param: str
    value: str


@dataclass(frozen=True)
class PriorContext:
    utterances: tuple[str, ...]
    profile: str
    tool_results: tuple[str, ...]
    assistant_text: tuple[str, ...]

    def counts(self) -> Counter:
        bag: Counter = Counter()
        for text in (
            self.profile,
            *self.utterances,
            *self.tool_results,
            *self.assistant_text,
        ):
            bag.update(tokenize(text))
        return bag

    def last_utterance(self) -> str:
        return self.utterances[-1] if self.utterances else ""


@dataclass
class RowVerdict:
    row_id: str
    block_reasons: list[str] = field(default_factory=list)
    flag_reasons: list[str] = field(default_factory=list)
    recalls: list[tuple[int, int]] = field(default_factory=list)
    summary: str = ""


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(unicodedata.normalize("NFC", str(text)).lower())


def _fraction(limit: float) -> Fraction:
    return Fraction(str(limit))


def validate_config(config: GateConfig) -> None:
    if config.split not in {"all", "holdout", "rest"}:
        raise ValueError("split must be all, holdout, or rest")
    if not 0 <= config.holdout_frac <= 1:
        raise ValueError("holdout_frac must be between 0 and 1")
    for name in (
        "recall_block",
        "recall_flag",
        "drop_recall_block",
        "drop_recall_flag",
    ):
        value = getattr(config, name)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0 <= value <= 1
        ):
            raise ValueError(f"{name} must be between 0 and 1")
    if config.recall_block > config.recall_flag:
        raise ValueError("recall_block must be <= recall_flag")
    if config.drop_recall_block > config.drop_recall_flag:
        raise ValueError("drop_recall_block must be <= drop_recall_flag")
    if isinstance(config.length_ratio, bool) or not isinstance(
        config.length_ratio, (int, float)
    ):
        raise ValueError("length_ratio must be a number > 0")
    if not config.length_ratio > 0:
        raise ValueError("length_ratio must be > 0")
    if config.examples < 0:
        raise ValueError("examples must be >= 0")


def split_unit(row_id: str, seed: int) -> Fraction:
    digest = hashlib.sha256(f"{seed}\n{row_id}".encode("utf-8")).digest()
    return Fraction(int.from_bytes(digest[:8], "big"), 2**64)


def split_of(row_id: str, *, seed: int, holdout_frac: float) -> str:
    if split_unit(row_id, seed) < _fraction(holdout_frac):
        return "holdout"
    return "rest"


def in_split(row_id: str, config: GateConfig) -> bool:
    if config.split == "all":
        return True
    return (
        split_of(row_id, seed=config.seed, holdout_frac=config.holdout_frac)
        == config.split
    )


def _overlap(needle: list[str], hay: Counter) -> int:
    return sum(min(needle.count(token), hay[token]) for token in set(needle))


def _band(numer: int, denom: int, low: float, high: float) -> str:
    left = Fraction(numer, denom)
    if left < _fraction(low):
        return "block"
    if left <= _fraction(high):
        return "flag"
    return "pass"


def _too_long(arg_count: int, last_count: int, limit: float) -> bool:
    if arg_count == 0:
        return False
    if last_count == 0:
        return True
    return Fraction(arg_count, last_count) > _fraction(limit)


def _histogram_label(numer: int, denom: int) -> str:
    if numer >= denom:
        return HISTOGRAM_LABELS[-1]
    index = (numer * 10) // denom
    return HISTOGRAM_LABELS[index]


def _user_utterance(body: str) -> str:
    stripped = _TOOL_RESPONSE.sub(" ", body)
    if "<user_speech" in stripped:
        mains = [match.group(1).strip() for match in _SPEECH_MAIN.finditer(stripped)]
        return "\n".join(main for main in mains if main)
    return stripped.strip()


def parse_prior(prior: str) -> PriorContext:
    utterances: list[str] = []
    assistants: list[str] = []
    bare_tools: list[str] = []
    for match in _TURN.finditer(prior):
        role, body = match.group(1), match.group(2)
        if role == "user":
            utterance = _user_utterance(body)
            if utterance:
                utterances.append(utterance)
        elif role == "assistant":
            text = body.strip()
            if text:
                assistants.append(text)
        elif role == "tool" and "<tool_response" not in body:
            text = body.strip()
            if text:
                bare_tools.append(text)
    profile_match = _PROFILE.search(prior)
    profile = profile_match.group(1).strip() if profile_match else ""
    tagged = [
        match.group(1).strip()
        for match in _TOOL_RESPONSE.finditer(prior)
        if match.group(1).strip()
    ]
    return PriorContext(
        tuple(utterances), profile, tuple(tagged + bare_tools), tuple(assistants)
    )


def fuzzy_index(render: str) -> dict[str, set[str]] | None:
    match = _TOOLS.search(render)
    if match is None:
        return None
    found: dict[str, set[str]] = {}
    parsed = False
    for line in match.group(1).splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        function = obj.get("function") if isinstance(obj.get("function"), dict) else obj
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        properties = (
            (function.get("parameters") or {}).get("properties")
            if isinstance(function.get("parameters"), dict)
            else None
        )
        if not isinstance(name, str) or not isinstance(properties, dict):
            continue
        parsed = True
        fuzzy = {
            key
            for key, schema in properties.items()
            if isinstance(schema, dict) and schema.get("x-match") == "fuzzy"
        }
        found[name] = fuzzy
    if not parsed:
        return None
    return found


def _stringify(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def parse_calls(label: str) -> list[tuple[str, dict[str, str]]]:
    calls: list[tuple[str, dict[str, str]]] = []
    for function in _FUNCTION.finditer(label):
        params: dict[str, str] = {}
        for parameter in _PARAMETER.finditer(function.group(2)):
            params[parameter.group(1)] = parameter.group(2).strip()
        calls.append((function.group(1), params))
    if calls:
        return calls
    for block in _TOOL_CALL.finditer(label):
        try:
            obj = json.loads(block.group(1))
        except json.JSONDecodeError:
            continue
        if (
            isinstance(obj, dict)
            and isinstance(obj.get("name"), str)
            and isinstance(obj.get("arguments"), dict)
        ):
            calls.append(
                (
                    obj["name"],
                    {key: _stringify(value) for key, value in obj["arguments"].items()},
                )
            )
    return calls


def split_label(render: str) -> tuple[str, str]:
    index = render.rfind(_ASSISTANT_MARK)
    if index < 0:
        return render, ""
    return render[:index], render[index + len(_ASSISTANT_MARK) :]


def render_text(row: dict) -> str:
    segments = row.get("segments")
    if not isinstance(segments, list):
        raise ValueError("segments")
    parts: list[str] = []
    for segment in segments:
        if (
            not isinstance(segment, (list, tuple))
            or not segment
            or not isinstance(segment[0], str)
        ):
            raise ValueError("segment")
        parts.append(segment[0])
    return "".join(parts)


def _quoted_or_cued(utterance: str) -> str:
    spans = [
        part for match in _QUOTED.finditer(utterance) for part in match.groups() if part
    ]
    if not spans:
        cue = _CUE.search(utterance)
        if cue:
            spans = [cue.group(1).strip()]
    best = ""
    best_count = 0
    for span in spans:
        count = len(tokenize(span))
        if count > best_count:
            best, best_count = span, count
    return best


def _short(text: str) -> str:
    return " ".join(tokenize(text)[:4])


def judge_row(row: dict, config: GateConfig) -> RowVerdict:
    row_id = str(row.get("id", ""))
    verdict = RowVerdict(row_id)
    if not config.enabled:
        return verdict
    try:
        render = render_text(row)
    except ValueError:
        verdict.block_reasons.append("malformed_row")
        verdict.summary = "malformed segments"
        return verdict
    prior_text, label = split_label(render)
    catalog = fuzzy_index(render)
    calls = parse_calls(label)
    if catalog is None and calls:
        verdict.flag_reasons.append("unparsed_catalog")
        return verdict
    if not catalog or not calls:
        return verdict
    prior = parse_prior(prior_text)
    context = prior.counts()
    last_tokens = tokenize(prior.last_utterance())
    fuzzy_args: list[FuzzyArg] = []
    notes: list[str] = []
    for tool_name, params in calls:
        fuzzy_names = catalog.get(tool_name, set())
        for param, value in params.items():
            if param not in fuzzy_names:
                continue
            arg_tokens = tokenize(value)
            if not arg_tokens:
                continue
            arg = FuzzyArg(tool_name, param, value)
            fuzzy_args.append(arg)
            numer = _overlap(arg_tokens, context)
            denom = len(arg_tokens)
            verdict.recalls.append((numer, denom))
            recall_outcome = _band(
                numer, denom, config.recall_block, config.recall_flag
            )
            too_long = _too_long(denom, len(last_tokens), config.length_ratio)
            if recall_outcome == "block":
                verdict.block_reasons.append("fuzzy_low_recall")
            elif recall_outcome == "flag":
                verdict.flag_reasons.append("fuzzy_manual_read")
            if too_long:
                verdict.block_reasons.append("fuzzy_too_long")
            ratio_text = "inf" if not last_tokens else f"{denom / len(last_tokens):.2f}"
            notes.append(
                f"tool={tool_name} param={param} recall={numer / denom:.2f} "
                f"ratio={ratio_text} arg={_short(value)}"
            )
    span = _quoted_or_cued(prior.last_utterance())
    span_tokens = tokenize(span)
    if span_tokens and fuzzy_args:
        best = fuzzy_args[0]
        best_numer = -1
        for arg in fuzzy_args:
            numer = _overlap(span_tokens, Counter(tokenize(arg.value)))
            if numer > best_numer:
                best, best_numer = arg, numer
        outcome = _band(
            best_numer,
            len(span_tokens),
            config.drop_recall_block,
            config.drop_recall_flag,
        )
        one_token = len(span_tokens) < 2
        action = "flag" if one_token and outcome != "pass" else None
        if not one_token and outcome in {"block", "flag"}:
            action = outcome
        if action == "block":
            verdict.block_reasons.append("dropped_user_value")
        elif action == "flag":
            verdict.flag_reasons.append("dropped_user_value")
        if action:
            suffix = " one_token=1" if one_token else ""
            notes.append(
                f"tool={best.tool} param={best.param} content_recall="
                f"{best_numer / len(span_tokens):.2f} span={_short(span)}{suffix}"
            )
    verdict.block_reasons = [
        reason for reason in BLOCK_REASONS if reason in verdict.block_reasons
    ]
    seen_flags: list[str] = []
    for reason in list(FLAG_REASONS) + ["unparsed_catalog"]:
        if reason in verdict.flag_reasons and reason not in seen_flags:
            seen_flags.append(reason)
    verdict.flag_reasons = seen_flags
    verdict.summary = "; ".join(notes)[:400]
    return verdict


def evaluate_path(path: Path, config: GateConfig) -> dict:
    with path.open(encoding="utf-8") as handle:
        return evaluate_lines(handle, config)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Block invented or dropped fuzzy values in an SFT jsonl."
    )
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--examples", required=True, type=int)
    parser.add_argument("--seed", type=int, default=70)
    parser.add_argument("--split", choices=("all", "holdout", "rest"), default="all")
    parser.add_argument("--holdout-frac", type=float, default=0.2)
    parser.add_argument("--recall-block", type=float, default=CALIBRATED_RECALL_BLOCK)
    parser.add_argument("--recall-flag", type=float, default=CALIBRATED_RECALL_FLAG)
    parser.add_argument("--length-ratio", type=float, default=CALIBRATED_LENGTH_RATIO)
    parser.add_argument(
        "--drop-recall-block", type=float, default=CALIBRATED_RECALL_BLOCK
    )
    parser.add_argument(
        "--drop-recall-flag", type=float, default=CALIBRATED_RECALL_FLAG
    )
    parser.add_argument("--gate", choices=("on", "off"), default="off")
    return parser


def _same_output_path(input_path: Path, out_path: Path) -> bool:
    input_resolved = input_path.resolve()
    out_resolved = out_path.resolve()
    if input_resolved.is_file() and out_resolved.is_file():
        return os.path.samefile(input_resolved, out_resolved)
    return os.path.realpath(input_resolved) == os.path.realpath(out_resolved)


def config_from_args(args: argparse.Namespace) -> GateConfig:
    return GateConfig(
        enabled=args.gate == "on",
        recall_block=args.recall_block,
        recall_flag=args.recall_flag,
        length_ratio=args.length_ratio,
        drop_recall_block=args.drop_recall_block,
        drop_recall_flag=args.drop_recall_flag,
        seed=args.seed,
        holdout_frac=args.holdout_frac,
        split=args.split,
        examples=args.examples,
    )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = config_from_args(args)
        validate_config(config)
    except ValueError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    if not args.input.is_file():
        print("config error: input file not found", file=sys.stderr)
        return 2
    if _same_output_path(args.input, args.out):
        print(
            "config error: --out must not be the same file as --input "
            "(resolved paths match)",
            file=sys.stderr,
        )
        return 2
    report = evaluate_path(args.input, config)
    args.out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"total={report['total']} blocked={report['blocked']} split={report['split']}"
    )
    return 0
