"""Bounded visible-context extraction and direct stock Underthesea CRF NER."""
from collections.abc import Mapping
from dataclasses import dataclass, field
from importlib import import_module
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
import unicodedata

MAX_DEPTH = 12
MAX_NODES = 4096
MAX_MAPPING_KEYS = 4096
MAX_INPUT_STRINGS = 128
MAX_STRING_CHARS = 512
MAX_INPUT_CHARS = 8192
MAX_PHRASE_CHARS = 96
MAX_PHRASES = 32
MAX_SERIALIZED_CHARS = 1024


def _forbidden_key(key):
    key = key.casefold()
    return key in {"id", "ids"} or key.endswith(("_id", "_ids"))


def _protocol_invalid(text):
    return (not text.strip() or any(c in "/:\\\u2028\u2029" or
            unicodedata.category(c) == "Cc" for c in text))


def validate_hotwords(hotwords):
    """Validate the native slash protocol; never repair or truncate an input."""
    if not isinstance(hotwords, str):
        raise TypeError("hotwords must be a string")
    if not hotwords:
        return 0
    phrases = hotwords.split("/")
    if len(phrases) > MAX_PHRASES or len(hotwords) > MAX_SERIALIZED_CHARS:
        raise ValueError("hotword protocol budget exceeded")
    if any(_protocol_invalid(p) or len(p) > MAX_PHRASE_CHARS for p in phrases):
        raise ValueError("invalid hotword phrase")
    return len(phrases)


@dataclass
class SelectionAudit:
    visited_nodes: int = 0
    mapping_keys_examined: int = 0
    rejected_mapping_budget: int = 0
    mapping_key_limit_exhausted: bool = False
    accepted_strings: int = 0
    accepted_characters: int = 0
    skipped_overlong_strings: int = 0
    skipped_deep_subtrees: int = 0
    skipped_budget_nodes: int = 0
    input_string_length_exceeded: bool = False
    depth_limit_exceeded: bool = False
    node_limit_exhausted: bool = False
    input_count_exhausted: bool = False
    input_characters_exhausted: bool = False
    ner_calls: int = 0
    ner_seconds: float = 0.0
    entity_spans: int = 0
    rejected_protocol: int = 0
    duplicate_phrases: int = 0
    rejected_phrase_length: int = 0
    rejected_phrase_budget: int = 0
    rejected_serialized_budget: int = 0
    selected_phrases: int = 0
    serialized_characters: int = 0

    def aggregate(self):

        return dict(vars(self))


@dataclass(frozen=True)
class NerSelection:
    """Phrases and native hotwords are local-only diagnostic outputs."""
    phrases: tuple[str, ...]
    encoded_phrases: tuple[str, ...]
    hotwords: str
    audit: SelectionAudit = field(compare=False)

    def aggregate(self):
        return self.audit.aggregate()


class _VisibleWalker:
    def __init__(self, audit):
        self.audit = audit
        self.stopped = False

    def enter(self, depth):
        if self.stopped:
            return False
        a = self.audit
        if a.visited_nodes >= MAX_NODES:
            a.node_limit_exhausted = True
            a.skipped_budget_nodes += 1
            self.stopped = True
            return False
        a.visited_nodes += 1
        if depth > MAX_DEPTH:
            a.depth_limit_exceeded = True
            a.skipped_deep_subtrees += 1
            return False
        return True

    def strings(self, value, depth=0):
        if not self.enter(depth):
            return
        a = self.audit
        if isinstance(value, str):
            if len(value) > MAX_STRING_CHARS:
                a.input_string_length_exceeded = True
                a.skipped_overlong_strings += 1
                return
            if a.accepted_characters + len(value) > MAX_INPUT_CHARS:
                a.input_characters_exhausted = True
                a.skipped_budget_nodes += 1
                self.stopped = True
                return
            a.accepted_strings += 1
            a.accepted_characters += len(value)
            yield value
            if a.accepted_strings >= MAX_INPUT_STRINGS:
                a.input_count_exhausted = True
                self.stopped = True
            if a.accepted_characters >= MAX_INPUT_CHARS:
                a.input_characters_exhausted = True
                self.stopped = True
        elif isinstance(value, Mapping):


            key_count = len(value)
            if key_count > MAX_MAPPING_KEYS - a.mapping_keys_examined:
                a.mapping_key_limit_exhausted = True
                a.rejected_mapping_budget += 1
                self.stopped = True
                return
            a.mapping_keys_examined += key_count
            for key in sorted(k for k in value if isinstance(k, str) and not _forbidden_key(k)):
                if self.stopped:
                    break
                yield from self.strings(value[key], depth + 1)
        elif isinstance(value, list):
            for child in value:
                if self.stopped:
                    break
                yield from self.strings(child, depth + 1)


def visible_strings(sample, audit=None):

    audit = audit if audit is not None else SelectionAudit()
    walker = _VisibleWalker(audit)
    context = sample.get("context")
    if isinstance(context, Mapping) and "user_profile" in context:
        yield from walker.strings(context["user_profile"])
    history = sample.get("history")
    if not isinstance(history, list):
        return
    for turn in history:
        if not walker.enter(0):
            break
        if not isinstance(turn, Mapping) or turn.get("role") != "assistant":
            continue
        for key in ("text", "tool_results"):
            if walker.stopped:
                return
            if key in turn:
                yield from walker.strings(turn[key])
        calls = turn.get("tool_calls")
        if isinstance(calls, list):
            for call in calls:
                if not walker.enter(0):
                    return
                if isinstance(call, Mapping) and "arguments" in call:
                    yield from walker.strings(call["arguments"])


def bio_entities(rows):

    if not isinstance(rows, (list, tuple)):
        raise TypeError("NER must return a sequence of four-column rows")
    spans, words, current = [], [], None

    def flush():
        if words:
            spans.append(" ".join(words))
            words.clear()

    for row in rows:
        if (not isinstance(row, (tuple, list)) or len(row) != 4 or
                not all(isinstance(value, str) for value in row)):
            raise ValueError("malformed Underthesea CRF row")
        token, _, _, tag = row
        if tag == "O":
            flush()
            current = None
        elif tag.startswith(("B-", "I-")) and len(tag) > 2 and not any(c.isspace() for c in tag):
            kind = tag[2:]
            if tag.startswith("B-") or current != kind:
                flush()
            words.append(token)
            current = kind
        else:
            raise ValueError("malformed Underthesea BIO tag")
    flush()
    return spans


class UndertheseaCRF:
    """Stock 8.3 CRF path; local packaged assets are checked before any call."""
    required_assets = (
        "pipeline/ner/ner_crf_2017_10_12.bin",
        "pipeline/chunking/chunk_crf_2017_10_12.bin",
        "pipeline/pos_tag/pos_crf_2017_10_11.bin",
        "pipeline/text_normalize/tn_rules_2023_07_14.bin",
        "pipeline/word_tokenize/models/ws_crf_vlsp2013_20230727/dictionary.bin",
        "pipeline/word_tokenize/models/ws_crf_vlsp2013_20230727/models.bin",
        "pipeline/word_tokenize/models/ws_crf_vlsp2013_20230727/features.bin",
    )

    def __init__(self):
        if version("underthesea") != "8.3.0":
            raise RuntimeError("raw reset requires underthesea 8.3.0")
        package = import_module("underthesea")
        root = Path(package.__file__).resolve().parent

        self.asset_paths = tuple(root / name for name in self.required_assets)
        for asset in self.asset_paths:
            if not asset.is_file():
                raise FileNotFoundError(asset)
        self._ner = package.ner

    def __call__(self, text):
        return self._ner(text, deep=False)


def select_context(sample, *, ner=None):
    """Select bounded raw NER spans; injected ner is for fabricated tests only."""
    ner = UndertheseaCRF() if ner is None else ner
    audit = SelectionAudit()
    phrases, encoded, seen = [], [], set()
    for text in visible_strings(sample, audit):
        start = perf_counter()
        rows = ner(text)
        audit.ner_seconds += perf_counter() - start
        audit.ner_calls += 1
        for span in bio_entities(rows):
            audit.entity_spans += 1
            if _protocol_invalid(span):
                audit.rejected_protocol += 1
                continue
            if len(span) > MAX_PHRASE_CHARS:
                audit.rejected_phrase_length += 1
                continue
            phrase = " ".join(unicodedata.normalize("NFC", span).split())
            native = phrase.upper()
            if _protocol_invalid(native):
                audit.rejected_protocol += 1
                continue
            if len(phrase) > MAX_PHRASE_CHARS or len(native) > MAX_PHRASE_CHARS:
                audit.rejected_phrase_length += 1
                continue
            key = phrase.casefold()
            if key in seen:
                audit.duplicate_phrases += 1
                continue
            seen.add(key)
            if len(phrases) >= MAX_PHRASES:
                audit.rejected_phrase_budget += 1
                continue
            extra = len(native) + bool(encoded)
            if audit.serialized_characters + extra > MAX_SERIALIZED_CHARS:
                audit.rejected_serialized_budget += 1
                continue
            phrases.append(phrase)
            encoded.append(native)
            audit.serialized_characters += extra
    audit.selected_phrases = len(phrases)
    hotwords = "/".join(encoded)
    validate_hotwords(hotwords)
    return NerSelection(tuple(phrases), tuple(encoded), hotwords, audit)
