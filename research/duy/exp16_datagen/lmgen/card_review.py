from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

_STOP = frozenset({"a", "an", "the", "and", "or", "of", "for", "to", "with", "by", "on", "in", "at", "per", "from", "into"})
_TYPES = frozenset({"string", "integer", "number", "boolean", "array", "object"})
_KINDS = frozenset({"read", "write"})
_LOCAL = re.compile(r"^[a-z][a-z0-9_]*$")


@dataclass(frozen=True)
class TrainApp:


    id: str
    name_vi: str
    tool_names: frozenset[str]


@dataclass(frozen=True)
class CardDecision:


    card_id: str
    action: str
    reason: str


def train_apps_from_catalog(catalog: Mapping) -> tuple[TrainApp, ...]:

    apps = []
    for app in catalog.get("apps", []):
        names: list[str] = []
        for tool in app.get("tools") or []:
            if isinstance(tool, str):
                names.append(tool)
            elif isinstance(tool, Mapping) and isinstance(tool.get("name"), str):
                names.append(tool["name"])
        apps.append(TrainApp(id=str(app.get("id", "")), name_vi=str(app.get("name_vi", "")),
                             tool_names=frozenset(names)))
    return tuple(apps)


def review_cards(cards: Sequence[Mapping], train_apps: Sequence[TrainApp]) -> tuple[CardDecision, ...]:

    names, domains = _train_index(train_apps)
    return tuple(_one(card, names, domains) for card in cards)


def _train_index(train_apps: Sequence[TrainApp]) -> tuple[set[str], tuple[tuple[str, frozenset[str]], ...]]:
    names: set[str] = set()
    domains: list[tuple[str, frozenset[str]]] = []
    for app in train_apps:
        if app.id:
            names.add(app.id.casefold())
            domains.append((app.id, _tokens(app.id)))
        if app.name_vi:
            names.add(app.name_vi.casefold())
        for tool in app.tool_names:
            names.add(tool.casefold())
            if "." in tool:
                names.add(tool.split(".", 1)[1].casefold())
    return names, tuple(domains)


def _one(card: Mapping, names: set[str], domains: tuple[tuple[str, frozenset[str]], ...]) -> CardDecision:
    card_id = card.get("id")
    if not isinstance(card_id, str) or not card_id:
        return CardDecision("", "drop", "drop: card has no id")
    if card_id.casefold() in names:
        return CardDecision(card_id, "drop", f"drop: id {card_id!r} matches a train app id, tool name, or name_vi")
    domain = card.get("domain")
    if not isinstance(domain, str) or not domain.strip():
        return CardDecision(card_id, "drop", "drop: card has no domain")
    words = _tokens(domain)
    matched = [app_id for app_id, app_words in domains if app_words and app_words == words]
    if matched:
        return CardDecision(card_id, "drop", f"drop: domain {domain!r} matches train app {matched[0]!r}")
    if "tools" not in card:
        return CardDecision(
            card_id, "admit",
            f"admit: domain {domain!r} equals no train app id, id {card_id!r} is not a train name, "
            "and the card has no tool schema")
    problems = _schema_problems(card_id, card.get("tools"))
    if problems:
        return CardDecision(card_id, "drop", "drop: tool schema: " + "; ".join(problems))
    return CardDecision(
        card_id, "admit",
        f"admit: domain {domain!r} equals no train app id, id {card_id!r} is not a train name, "
        "and the tool schema matches the spec")


def _tokens(text: str) -> frozenset[str]:
    words = re.findall(r"[a-z0-9]+", text.casefold().replace("_", " "))
    out = []
    for word in words:
        if word in _STOP:
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        out.append(word)
    return frozenset(out)


def _schema_problems(card_id: str, tools: object) -> list[str]:

    if not isinstance(tools, list):
        return ["tools is not a list"]
    if not tools:
        return ["tools is empty"]
    problems: list[str] = []
    for index, tool in enumerate(tools):
        prefix = f"tools[{index}]"
        if not isinstance(tool, Mapping):
            problems.append(f"{prefix} is not an object")
            continue
        name = tool.get("name")
        if not isinstance(name, str) or not _name_ok(card_id, name):
            problems.append(f"{prefix} name must be a local identifier or {card_id}.tool")
        if tool.get("kind") not in _KINDS:
            problems.append(f"{prefix} kind must be read or write")
        description = tool.get("description")
        if not isinstance(description, str) or not description.strip():
            problems.append(f"{prefix} description must be a non-empty string")
        params = tool.get("parameters")
        if not isinstance(params, Mapping):
            problems.append(f"{prefix} parameters must be an object")
        else:
            problems.extend(_parameter_problems(prefix, params))
        if "returns" in tool and not isinstance(tool.get("returns"), str):
            problems.append(f"{prefix} returns must be a string")
    return problems


def _name_ok(card_id: str, name: str) -> bool:
    if _LOCAL.match(name):
        return True
    app, dot, local = name.partition(".")
    return bool(dot) and "." not in local and app == card_id and bool(_LOCAL.match(app)) and bool(_LOCAL.match(local))


def _parameter_problems(prefix: str, params: Mapping) -> list[str]:
    problems: list[str] = []
    if "type" in params and params.get("type") != "object":
        problems.append(f"{prefix} parameters.type must be object")
    props = params.get("properties")
    if not isinstance(props, Mapping):
        return problems + [f"{prefix} parameters.properties must be an object"]
    required = params.get("required", [])
    if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
        problems.append(f"{prefix} parameters.required must be a list of names")
    elif any(item not in props for item in required):
        problems.append(f"{prefix} parameters.required names must be properties")
    for prop_name, spec in props.items():
        label = f"{prefix}.{prop_name}"
        if not isinstance(prop_name, str) or not _LOCAL.match(prop_name):
            problems.append(f"{prefix} property {prop_name!r} is not an identifier")
        if not isinstance(spec, Mapping):
            problems.append(f"{label} must be an object")
            continue
        problems.extend(_property_problems(label, spec))
    if "x-one-of" in params:
        groups = params.get("x-one-of")
        ok = (isinstance(groups, list) and groups and all(
            isinstance(group, list) and group and all(isinstance(name, str) and name in props for name in group)
            for group in groups))
        if not ok:
            problems.append(f"{prefix} x-one-of must be groups of property names")
    return problems


def _property_problems(label: str, spec: Mapping) -> list[str]:
    problems: list[str] = []
    kind = spec.get("type")
    if kind not in _TYPES:
        return [f"{label} type is missing or not a spec type"]
    if kind == "array":
        items = spec.get("items")
        if not isinstance(items, Mapping) or items.get("type") not in _TYPES:
            problems.append(f"{label} array needs items.type")
    if "enum" in spec:
        enum = spec.get("enum")
        if kind != "string" or not isinstance(enum, list) or not enum:
            problems.append(f"{label} enum needs a non-empty list on a string property")
    for bound in ("minimum", "maximum"):
        if bound in spec:
            value = spec.get(bound)
            if kind not in ("integer", "number") or isinstance(value, bool) or not isinstance(value, (int, float)):
                problems.append(f"{label} {bound} needs a number on a numeric property")
    if "format" in spec and not isinstance(spec.get("format"), str):
        problems.append(f"{label} format must be a string")
    if "x-ref" in spec and (not isinstance(spec.get("x-ref"), str) or not spec.get("x-ref").strip()):
        problems.append(f"{label} x-ref must be a non-empty string")
    if "x-match" in spec and spec.get("x-match") != "fuzzy":
        problems.append(f"{label} x-match must be fuzzy")
    return problems
