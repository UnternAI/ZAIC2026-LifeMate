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


def ask_shape_rejected(params, required, *, allow_multi: bool = False, ask_all_required: bool = False) -> bool:
    if ask_all_required:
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
