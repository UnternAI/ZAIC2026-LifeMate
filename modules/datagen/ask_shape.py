from __future__ import annotations


def askable_names(parameters: dict) -> set[str]:
    required = parameters.get("required") or []
    groups = parameters.get("x-one-of") or []
    return set(required) | {key for group in groups for key in group}


def ask_count_rejected(params, *, allow_multi: bool) -> bool:
    if not allow_multi:
        return len(params) != 1
    return len(params) < 1


def _names_are_exact(params, required) -> bool:
    if not isinstance(params, list) or not all(isinstance(name, str) for name in params):
        return False
    expected = set(required)
    return len(params) == len(set(params)) == len(expected) and set(params) == expected


def incomplete_target(schema: dict, derivable) -> tuple[set[str], tuple[frozenset[str], ...]]:

    required = schema.get("required") or []
    needed = {name for name in required if isinstance(name, str)}
    _, groups = underivable_target(schema, derivable)
    return needed, groups


def underivable_target(schema: dict, derivable) -> tuple[set[str], tuple[frozenset[str], ...]]:

    known = set(derivable)
    required = schema.get("required") or []
    needed = {name for name in required if isinstance(name, str) and name not in known}
    groups = []
    raw = schema.get("x-one-of") or []
    if isinstance(raw, list):
        for group in raw:
            if not isinstance(group, (list, tuple)):
                continue
            names = frozenset(key for key in group if isinstance(key, str))
            if names and names.isdisjoint(known):
                groups.append(names)
    return needed, tuple(groups)


def _cover_rejected(params, required, groups) -> bool:
    if not isinstance(params, list) or not all(isinstance(name, str) for name in params):
        return True
    if len(params) != len(set(params)):
        return True
    chosen = set(params)
    required = set(required)
    if not required <= chosen:
        return True
    extra = set(chosen)
    for group in groups:
        hit = chosen & set(group)
        if len(hit) < 1:
            return True
        extra -= hit
    extra -= required
    return bool(extra)


def ask_shape_rejected(params, required, *, allow_multi: bool = False, ask_all_required: bool = False,
                       groups=()) -> bool:
    if ask_all_required:
        if groups:
            return _cover_rejected(params, required, groups)
        return not _names_are_exact(params, required)
    if not isinstance(params, list):
        return True
    if allow_multi:
        if len(params) < 1:
            return True
        return any(name not in required for name in params)
    if ask_count_rejected(params, allow_multi=False):
        return True
    return params[0] not in required
