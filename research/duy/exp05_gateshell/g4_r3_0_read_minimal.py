from __future__ import annotations

import argparse
import re
import unicodedata
from typing import Iterable

import gs_common

import gates
from g2_read_paging_drop import PAGING, RECENT_COUNT
from gs_registry import flags, hook

FLAG = "g4_r3_0_read_minimal"
CLASS_OF_CELL = {c: c.rsplit(".", 1)[1] for c in CELLS}


def _folded(pattern: str, drop: tuple) -> "re.Pattern":
    for w in drop:
        pattern = pattern.replace("|" + w, "").replace(w + "|", "")
    return re.compile(strip_marks(pattern))


FOLDED_INFO = _folded(gates.INFO_CUE.pattern, _FOLD_DROP_INFO)
FOLDED_RETRACT = _folded(gates.RETRACT_CUE.pattern, _FOLD_DROP_RETRACT)


def has_cue(text: str) -> bool:

    if gates.INFO_CUE.search(text) or gates.RETRACT_CUE.search(text):
        return True
    return bool(text) and strip_marks(text) == text and bool(FOLDED_INFO.search(text) or FOLDED_RETRACT.search(text))


def _cells(value: str) -> tuple[str, ...]:
    got = tuple(c for c in (x.strip() for x in str(value).split(",")) if c)
    bad = [c for c in got if c not in CELLS]
    if bad or not got:
        raise argparse.ArgumentTypeError(
            f"--g4-r3-0-read-minimal-cells: choose from {','.join(CELLS)} (got {value!r})")
    return got


def flat_one_of(tool) -> set:
    return {p for grp in (tool.one_of or []) for p in (grp if isinstance(grp, list) else [grp])}


def cell_class(t, key: str, p: dict) -> str:

    if not isinstance(p, dict):
        return ""
    cl = gates.param_class(t, key, p)
    if cl == "attr":
        return "attr" if ("enum" in p or p.get("type") in SCALAR) else ""
    if cl == "free":
        return "" if (p.get("format") or p.get("pattern")) else "free"
    if cl == "window":
        return "window" if p.get("type", "string") == "string" else ""
    return ""


def minimal_drop(t, args: dict, classes: Iterable[str], text: str = "") -> list:

    classes, req, one_of = tuple(classes), set(t.required), flat_one_of(t)
    recent = bool(text and RECENT_COUNT.search(text))
    return [k for k in args if k in t.props and k not in req and k not in one_of
            and not (recent and k in PAGING)
            and cell_class(t, k, t.props[k]) in classes]


@hook
class G4R30ReadMinimal(gates.Gate):
    name, flag, order = "g4_r3_0_read_minimal", FLAG, 21

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, FLAG, False))

    def __init__(self, args, sample):
        super().__init__(args, sample)
        cells = tuple(getattr(args, "g4_r3_0_read_minimal_cells", None) or CELLS)
        self.classes = tuple(CLASS_OF_CELL[c] for c in cells)
        self.keep_multi = bool(getattr(args, "g4_r3_0_keep_multi_consumer", False))

    def rewrite(self, gate, call):
        t = self.tool(gate, call)
        args = call.arguments
        if t is None or t.kind != "read" or t.required or not isinstance(args, dict) or not args:
            return None
        if has_cue(self.text):
            return None
        cat = gates.Catalog.of(gate)
        if t.real not in cat.sources:
            return None
        if self.keep_multi and len(cat.consumers.get(t.real, ())) >= gates.MULTI_CONSUMER:
            return None
        drop = set(minimal_drop(t, args, self.classes, self.text))
        if not drop:
            return None
        return call.model_copy(update={"arguments": {k: v for k, v in args.items() if k not in drop}})
