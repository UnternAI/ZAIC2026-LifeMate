"""Opt-in context selection; entities come only from inference-visible fields.

This does not replace Sherpa's contextual decoder. Priority is a selection score,
not an acoustic confidence or a decoder boost. The legacy selector stays intact.
"""
from dataclasses import asdict, dataclass
import re
import unicodedata

from .hotwords import ENTITY_KEYS, HONORIFICS, _clean, _foreign, _strip_honorific


@dataclass(frozen=True)
class Candidate:
    text: str
    source: str
    turn: int
    field: str
    priority: int
    reason: str = "eligible"


@dataclass(frozen=True)
class Selection:
    selected: tuple[Candidate, ...]
    candidates: tuple[Candidate, ...]

    @property
    def words(self):
        return [c.text.upper() for c in self.selected]

    def audit(self):
        """Contains context text: write only to local, restricted diagnostics."""
        chosen = set(self.selected)
        return [dict(asdict(c), selected=c in chosen)
                for c in self.candidates]


def normalized_key(key):
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key)).lower()
    return re.sub(r"[^a-z0-9]+", "_", split).strip("_")


def _entity_field(key):
    key = normalized_key(key)
    return key in ENTITY_KEYS or key.endswith(("_name", "_title", "_label"))


def _values(obj, path=""):
    if isinstance(obj, dict):
        for key, value in obj.items():
            field = f"{path}.{key}" if path else str(key)
            if isinstance(value, str) and _entity_field(key):
                yield value, field
            elif isinstance(value, (dict, list)):
                yield from _values(value, field)
    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            yield from _values(value, f"{path}[{i}]")


def _caps(text):

    for sentence in re.split(r'[.!?…:;\n()\[\]"“”]+', unicodedata.normalize("NFC", text or "")):
        tokens = re.findall(r"[^\W\d_]+", sentence)
        run, start = [], 0
        for i, token in enumerate(tokens + [""]):
            if token and token[0].isupper():
                if not run:
                    start = i
                run.append(token)
            else:
                if len(run) >= 2 or (run and start > 0 and _foreign(run[0])):
                    yield " ".join(run)
                run = []


def _reason(raw, text, trusted):
    if not text:
        return "empty"
    if len(text) > 96 or len(text.split()) > 6:
        return "too_long"
    if re.search(r"[_@/\\]|https?://", raw):
        return "identifier_or_address"
    if not any(c.isalpha() for c in text):
        return "no_letters"
    if any(c.isdigit() for c in text) and not trusted:
        return "untrusted_number"
    if len(text.split()) == 1 and not trusted and not _foreign(text):
        return "untrusted_single_syllable"
    if text.casefold() in HONORIFICS:
        return "honorific_only"
    return "eligible"


def select_hotwords(item, *, mode="history+profile", max_n=20, ner=None):

    if mode not in {"none", "history", "history+profile"}:
        raise ValueError("Unsupported hotword mode")
    if not isinstance(max_n, int) or isinstance(max_n, bool) or max_n <= 0:
        raise ValueError("max_n must be a positive integer")
    if mode == "none":
        return Selection((), ())
    records = []
    history = item.get("history") or []

    def add(raw, source, turn, field, priority, trusted):
        if not isinstance(raw, str):
            return
        text = _clean(raw)
        for value in dict.fromkeys((text, _strip_honorific(text))):
            reason = _reason(raw, value, trusted)
            records.append(Candidate(value, source, turn, field, priority, reason))

    for turn, row in enumerate(history):
        if row.get("role") != "assistant":
            continue
        for value, field in _values(row.get("tool_results") or []):
            add(value, "tool_result", turn, field, 100, True)
        for call in row.get("tool_calls") or []:
            args = call.get("arguments") or {}
            if not isinstance(args, dict):
                continue
            for value, field in _values(args):
                add(value, "tool_argument", turn, field, 65, False)
            if isinstance(args.get("query"), str):
                add(args["query"], "tool_query", turn, "query", 55, False)
        text = row.get("text") or ""
        if ner is None:
            for value in _caps(text):
                add(value, "assistant_caps", turn, "text", 40, False)
        else:

            for value in ner(text):
                add(value, "assistant_ner", turn, "text", 50, True)
    if mode == "history+profile":
        profile = (item.get("context") or {}).get("user_profile") or {}
        for key in ("name", "city"):
            add(profile.get(key), "profile", -1, key, 80, True)
        for key in ("home_address", "work_address"):
            for segment in str(profile.get(key) or "").split(","):

                segment = re.sub(r"^\s*\d+[\w/]*\s+", "", segment)
                add(segment, "profile", -1, key, 75, True)
    ranked = sorted((c for c in records if c.reason == "eligible"),
                    key=lambda c: (-c.priority, -c.turn, c.text.casefold(), c.field))
    unique = {}
    for candidate in ranked:
        unique.setdefault(candidate.text.casefold(), candidate)
    ranked = list(unique.values())
    profile_slots = min(4, max_n // 5)
    selected = [c for c in ranked if c.source == "profile"][:profile_slots]
    chosen = {c.text.casefold() for c in selected}
    for candidate in ranked:
        if len(selected) >= max_n:
            break
        if candidate.text.casefold() not in chosen:
            selected.append(candidate)
            chosen.add(candidate.text.casefold())
    selected.sort(key=lambda c: (-c.priority, -c.turn, c.text.casefold(), c.field))
    return Selection(tuple(selected), tuple(records))


def underthesea_entities(text):

    from underthesea import ner

    result, current, kind = [], [], None
    for row in ner(text):
        token, tag = row[0], row[-1]
        if tag.startswith("I-") and current and tag[2:] == kind:
            current.append(token)
        else:
            if current:
                result.append(" ".join(current))
            current, kind = ([token], tag[2:]) if tag.startswith(("B-", "I-")) else ([], None)
    if current:
        result.append(" ".join(current))
    return result
