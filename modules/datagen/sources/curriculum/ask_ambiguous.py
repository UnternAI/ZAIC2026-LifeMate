from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from modules.datagen.sources.kinds import classify_source
from modules.datagen.sources.kinds import split_sft_row


_TOKEN = re.compile(r"[\w]+(?:-[\w]+)*", re.UNICODE)
_NAME_KEY = re.compile(
    r"^(?:name|title|full_name|display_name|name_vi)$|_(?:name|title)$"
)


_NOT_NAME = frozenset(
    {
        "assignee",
        "city",
        "address",
        "note",
        "description",
        "body",
        "content",
        "text",
        "subject",
        "email",
        "status",
        "message",
    }
)
_ENV_MARK = "_" + "environment"
_BANNED_PARTS = frozenset({"public" + "_test", "private" + "_test"})


@dataclass(frozen=True)
class Candidate:
    entity_id: str
    name: str
    source_tool: str
    type_key: str

    def as_dict(self) -> dict[str, str]:
        return {
            "id": self.entity_id,
            "name": self.name,
            "source_tool": self.source_tool,
            "type_key": self.type_key,
        }


@dataclass(frozen=True)
class Finding:
    sample_id: str
    kind: str
    tool: str
    param: str
    candidates: tuple[Candidate, ...]
    reason: str


@dataclass(frozen=True)
class NumberBinding:
    number: str
    unit: str | None
    noun: str | None

    def as_dict(self) -> dict[str, str | None]:
        return {"number": self.number, "unit": self.unit, "noun": self.noun}


@dataclass(frozen=True)
class _Entity:
    entity_id: str
    source_tool: str
    type_keys: frozenset[str]
    collection: str
    names: tuple[str, ...]
    own_account: bool


@dataclass(frozen=True)
class _Param:
    tool: str
    name: str
    xref: str | None
    source_tool: str | None
    description: str
    beneficiary: bool


def tokens(text: str) -> tuple[str, ...]:
    return tuple(match.group(0).casefold() for match in _TOKEN.finditer(text or ""))


def phrases_equal(left: str, right: str) -> bool:
    got = tokens(left)
    return bool(got) and got == tokens(right)


def text_contains_phrase(text: str, phrase: str) -> bool:

    needle = tokens(phrase)
    if not needle:
        return False
    hay = tokens(text)
    width = len(needle)
    for index in range(len(hay) - width + 1):
        if hay[index : index + width] != needle:
            continue
        nxt = hay[index + width] if index + width < len(hay) else None
        if nxt is not None and nxt not in _FOLLOW_OK:
            continue
        return True
    return False


def profile_value_fits(param_name: str, profile: dict, user_text: str) -> str | None:
    field = _PROFILE_FIELDS.get(param_name)
    if field is None or not isinstance(profile, dict):
        return None
    value = profile.get(field)
    if not isinstance(value, str) or not value.strip():
        return None
    if not text_contains_phrase(user_text, value):
        return None
    return value.strip()


def bind_numbers(text: str) -> tuple[NumberBinding, ...]:

    spans: list[tuple[int, int, str, str | None]] = []
    for match in _NUMBER_RE.finditer(text or ""):
        if match.group("prefix"):
            number = match.group("num")
            unit = "$"
        else:
            number = match.group("num2")
            raw_unit = match.group("unit")
            unit = raw_unit.casefold() if raw_unit else None
        if not number:
            continue
        spans.append((match.start(), match.end(), number, unit))
    words: list[tuple[int, str]] = []
    for match in _TOKEN.finditer(text or ""):
        if any(
            match.start() < end and match.end() > start for start, end, _, _ in spans
        ):
            continue
        words.append((match.start(), match.group(0).casefold()))
    ordered = sorted(
        [("w", start, word) for start, word in words]
        + [("n", start, "") for start, _, _, _ in spans],
        key=lambda item: (item[1], 0 if item[0] == "w" else 1),
    )
    rebuilt: list[tuple[str, str]] = []
    index_of: dict[int, int] = {}
    for kind, start, word in ordered:
        if kind == "w":
            rebuilt.append(("skip" if word in _SKIP_NOUN else "word", word))
        else:
            index_of[start] = len(rebuilt)
            rebuilt.append(("num", ""))
    bindings: list[NumberBinding] = []
    for start, _end, number, unit in spans:
        here = index_of[start]

        def nearest(
            step: int, origin: int = here, glued: str | None = unit
        ) -> tuple[int, str] | None:
            dist = 0
            cursor = origin + step
            while 0 <= cursor < len(rebuilt):
                kind, value = rebuilt[cursor]
                if kind == "num":
                    return None
                if kind == "skip" or (glued and value == glued):
                    cursor += step
                    continue
                dist += 1
                return dist, value
            return None

        left = nearest(-1)
        right = nearest(1)
        noun: str | None = None
        if left and right:
            noun = right[1] if right[0] <= left[0] else left[1]
        elif right:
            noun = right[1]
        elif left:
            noun = left[1]
        bindings.append(NumberBinding(number=number, unit=unit, noun=noun))
    return tuple(bindings)


def _has_stem(parts: set[str], stem: str) -> bool:
    return any(part == stem or part.startswith(stem) for part in parts)


def family_conflict(param_text: str, entity_text: str) -> bool:
    left = _stems(param_text)
    right = _stems(entity_text)
    for one, other in _FAMILY_PAIRS:
        if (_has_stem(left, one) and _has_stem(right, other)) or (
            _has_stem(left, other) and _has_stem(right, one)
        ):
            return True
    return False


def _banned(path: Path) -> bool:
    for part in Path(path).parts:
        if part in _BANNED_PARTS or part.endswith(_ENV_MARK):
            return True
    return False


def index_catalog(catalog: dict) -> dict[str, dict]:
    tools: dict[str, dict] = {}
    apps = catalog.get("apps") if isinstance(catalog, dict) else None
    if not isinstance(apps, list):
        raise ValueError("catalog apps missing")
    for app in apps:
        if not isinstance(app, dict):
            continue
        app_id = str(app.get("id") or "")
        for tool in app.get("tools") or []:
            if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
                continue
            copied = dict(tool)
            copied["_app"] = app_id or tool["name"].split(".", 1)[0]
            tools[tool["name"]] = copied
    if not tools:
        raise ValueError("catalog has no tools")
    return tools


def _installed(installed_apps, tools: dict[str, dict]) -> set[str]:
    apps = installed_apps
    if not isinstance(apps, dict):
        return set(tools)
    names: set[str] = set()
    for app, info in apps.items():
        raw = info.get("tools") if isinstance(info, dict) else info
        if not isinstance(raw, list):
            continue
        for name in raw:
            if not isinstance(name, str):
                continue
            if name in tools:
                names.add(name)
            elif f"{app}.{name}" in tools:
                names.add(f"{app}.{name}")
    return names


def _parse_result(result):
    if isinstance(result, str):
        stripped = result.strip()
        if not stripped or stripped[0] not in "{[":
            return None
        try:
            return json.loads(stripped)
        except json.JSONDecodeError:
            return None
    return result


def _names(node: dict) -> tuple[str, ...]:
    found: list[str] = []
    for key, value in node.items():
        if key in _NOT_NAME or not isinstance(value, str) or not value.strip():
            continue
        if _NAME_KEY.search(key):
            found.append(value.strip())
    return tuple(found)


def _walk(
    node, app: str, tool: str, collection: str | None, out: list[_Entity]
) -> None:
    if isinstance(node, list):
        for item in node:
            _walk(item, app, tool, collection, out)
        return
    if not isinstance(node, dict):
        return
    ident = node.get("id")
    names = _names(node)
    if isinstance(ident, (str, int)) and not isinstance(ident, bool) and names:
        keys = {f"tool:{tool}"}
        if collection:
            keys.add(f"{app}.{collection}")
        out.append(
            _Entity(str(ident), tool, frozenset(keys), collection or "", names, False)
        )
    for key, value in node.items():
        if isinstance(value, list):
            _walk(value, app, tool, str(key), out)
        elif isinstance(value, dict):
            _walk(value, app, tool, collection, out)


def _current_entities(calls: list, results: list) -> list[_Entity]:
    if not isinstance(calls, list) or not isinstance(results, list):
        return []
    found: list[_Entity] = []
    for call, result in zip(calls, results):
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            continue
        parsed = _parse_result(result)
        if parsed is None:
            continue
        tool = call["name"]
        app = tool.split(".", 1)[0]
        _walk(parsed, app, tool, None, found)
    return found


def _mark_own(entities: list[_Entity], profile: dict) -> list[_Entity]:
    own_ids = {
        str(profile[key])
        for key in ("account_id", "user_id")
        if isinstance(profile.get(key), str) and profile.get(key)
    }
    person = profile.get("name") if isinstance(profile.get("name"), str) else ""
    marked: list[_Entity] = []
    for entity in entities:
        own = entity.entity_id in own_ids
        accountish = any("account" in key for key in entity.type_keys)
        if (
            person
            and accountish
            and any(phrases_equal(person, name) for name in entity.names)
        ):
            own = True
        marked.append(
            _Entity(
                entity.entity_id,
                entity.source_tool,
                entity.type_keys,
                entity.collection,
                entity.names,
                own,
            )
        )
    return marked


def _accepts(param: _Param, entity: _Entity) -> bool:
    if param.xref is not None and param.xref not in entity.type_keys:
        return False
    if param.source_tool is not None and entity.source_tool != param.source_tool:
        return False
    if param.xref is None and param.source_tool is None:
        return False
    entity_type = entity.collection or " ".join(sorted(entity.type_keys))
    if family_conflict(f"{param.name} {param.xref or ''}", entity_type):
        return False
    if param.beneficiary and entity.own_account:
        return False
    return True


def _matched_name(user_text: str, entity: _Entity) -> str | None:
    for name in entity.names:
        if text_contains_phrase(user_text, name):
            return name
    return None


def detect(
    *,
    sample_id: str,
    user_text: str,
    profile: dict,
    installed_apps,
    calls: list,
    results: list,
    tools: dict[str, dict],
) -> tuple[list[Finding], Counter]:
    reasons: Counter = Counter()
    if not isinstance(profile, dict):
        profile = {}
    installed = _installed(installed_apps, tools)
    entities = _mark_own(_current_entities(calls, results), profile)
    findings: list[Finding] = []
    for tool_name in sorted(installed):
        schema = tools.get(tool_name)
        if schema is None:
            continue
        for param in _params_of(tool_name, schema):
            matched: list[Candidate] = []
            seen: set[str] = set()
            for entity in entities:
                name = _matched_name(user_text, entity)
                if name is None:
                    continue
                if not _accepts(param, entity):
                    if (
                        param.beneficiary
                        and entity.own_account
                        and (param.xref is None or param.xref in entity.type_keys)
                        and (
                            param.source_tool is None
                            or entity.source_tool == param.source_tool
                        )
                    ):
                        reasons["own_account"] += 1
                    else:
                        reasons["wrong_type"] += 1
                    continue
                if entity.entity_id in seen:
                    continue
                seen.add(entity.entity_id)
                type_key = param.xref or next(iter(sorted(entity.type_keys)))
                matched.append(
                    Candidate(entity.entity_id, name, entity.source_tool, type_key)
                )
            matched.sort(key=lambda item: item.entity_id)
            if len(matched) == 1:
                reasons["derivable"] += 1
                findings.append(
                    Finding(
                        sample_id,
                        "act",
                        param.tool,
                        param.name,
                        tuple(matched),
                        "derivable",
                    )
                )
            elif len(matched) >= 2:
                reasons["ambiguous"] += 1
                findings.append(
                    Finding(
                        sample_id,
                        "ask",
                        param.tool,
                        param.name,
                        tuple(matched),
                        "ambiguous",
                    )
                )
            else:
                reasons["no_name_match"] += 1
    return findings, reasons


def _arguments(
    finding: Finding, schema: dict, profile: dict, user_text: str
) -> dict[str, str]:
    args = {finding.param: finding.candidates[0].entity_id}
    props = (
        (schema.get("parameters") or {}).get("properties")
        if isinstance(schema.get("parameters"), dict)
        else {}
    )
    if not isinstance(props, dict):
        return args
    for name in props:
        if name == finding.param:
            continue
        filled = profile_value_fits(str(name), profile, user_text)
        if filled is not None:
            args[str(name)] = filled
    return args


def _fail(message: str, path: Path) -> int:
    print(f"{message}: {path}", file=sys.stderr)
    return 2


def _check_path(path: Path) -> int | None:
    if _banned(path):
        return _fail("refusing path", path)
    try:
        resolved = path.resolve()
    except OSError as exc:
        print(f"unreadable path: {path}: {exc}", file=sys.stderr)
        return 2
    if _banned(resolved):
        return _fail("refusing path", resolved)
    return None


def _read_jsonl(path: Path) -> tuple[list[dict] | None, int | None]:
    checked = _check_path(path)
    if checked:
        return None, checked
    if not path.is_file():
        return None, _fail("missing input", path)
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"unreadable input: {path}: {exc}", file=sys.stderr)
        return None, 2
    rows: list[dict] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            print(f"unreadable input: {path}", file=sys.stderr)
            return None, 2
        if not isinstance(item, dict):
            print(f"unreadable input: {path}", file=sys.stderr)
            return None, 2
        rows.append(item)
    return rows, None


def _read_catalog(path: Path) -> tuple[dict | None, int | None]:
    checked = _check_path(path)
    if checked:
        return None, checked
    if not path.is_file():
        return None, _fail("missing catalog", path)
    try:
        catalog = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        print(f"unreadable catalog: {path}", file=sys.stderr)
        return None, 2
    if not isinstance(catalog, dict):
        return None, _fail("unreadable catalog", path)
    return catalog, None


def _load_holdout(path: Path) -> tuple[set[str] | None, int | None]:
    checked = _check_path(path)
    if checked:
        return None, checked
    if not path.is_file():
        return None, _fail("missing holdout", path)
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"unreadable holdout: {path}: {exc}", file=sys.stderr)
        return None, 2
    ids = {
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.startswith("#")
    }
    return ids, None


def _pass_through(raw: str, holdout: set[str]) -> list[str]:
    kept: list[str] = []
    for line in raw.splitlines(keepends=True):
        stripped = line.strip()
        if not stripped:
            kept.append(line)
            continue
        try:
            row = json.loads(stripped)
        except json.JSONDecodeError:
            kept.append(line)
            continue
        if isinstance(row, dict) and _holdout_row(row, holdout):
            continue
        kept.append(line if line.endswith("\n") else line + "\n")
    return kept


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()
