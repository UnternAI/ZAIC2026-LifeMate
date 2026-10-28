from __future__ import annotations

import argparse
from typing import Any, Iterable

import gs_common
from lifemate import ASK, real_name

import gates
from gs_registry import flags, hook

CLASSES = ("enum", "free")
KEEP_NAMES = frozenset({"name", "title", "location"})


def _classes(value: str) -> tuple[str, ...]:
    got = tuple(c for c in (x.strip() for x in str(value).split(",")) if c)
    bad = [c for c in got if c not in CLASSES]
    if bad or not got:
        raise argparse.ArgumentTypeError(f"--g2-create-optdrop-classes: choose from {','.join(CLASSES)} (got {value!r})")
    return got


def flat_one_of(one_of: Any) -> set:

    out: set = set()
    for grp in one_of or []:
        if isinstance(grp, (list, tuple, set)):
            out.update(x for x in grp if isinstance(x, str))
        elif isinstance(grp, str):
            out.add(grp)
    return out


def is_creation(t, wide: bool = False) -> bool:
    req = t.required
    if wide:
        return not (req and all(t.props.get(k, {}).get("x-ref") for k in req))
    return any(not t.props.get(k, {}).get("x-ref") for k in req)


def is_place_like(key: str) -> bool:

    return key in KEEP_NAMES or key.endswith(KEEP_SUFFIXES)


def drop_class(key: str, p: dict) -> str:

    if not isinstance(p, dict) or p.get("x-ref") or gates.is_window_param(p):
        return ""
    if "enum" in p:
        return "enum"
    if p.get("type") == "string" and p.get("x-match") == "fuzzy" and not is_place_like(key):
        return "free"
    return ""


def droppable_keys(t, args: dict, classes: Iterable[str], wide: bool = False) -> list:

    if t is None or t.kind != "write" or not isinstance(args, dict) or not args or not is_creation(t, wide):
        return []
    classes, req, one_of = tuple(classes), set(t.required), flat_one_of(t.one_of)
    return [k for k in args
            if k in t.props and k not in req and k not in one_of and drop_class(k, t.props[k]) in classes]


@hook
class G2CreateOptDrop(gates.Gate):
    name, flag, order = "g2_create_optdrop", "g2_create_optdrop", 24

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, "g2_create_optdrop", False))

    def __init__(self, args, sample):
        super().__init__(args, sample)
        self.classes = tuple(getattr(args, "g2_create_optdrop_classes", None) or CLASSES)
        self.wide = bool(getattr(args, "g2_create_optdrop_wide", False))

    def rewrite(self, gate, call):
        if real_name(call.name) == ASK:
            return None
        t = gate.catalog.get(call.name)
        args = call.arguments
        drop = set(droppable_keys(t, args, self.classes, self.wide))
        if not drop:
            return None
        return call.model_copy(update={"arguments": {k: v for k, v in args.items() if k not in drop}})
