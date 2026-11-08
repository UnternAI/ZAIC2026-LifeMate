from __future__ import annotations

import argparse
from typing import Iterable

import gs_common

import gates
from gs_registry import flags, hook

CELLS = ("src.noreq.attr", "src.noreq.free")
CLASS_OF_CELL = {c: c.rsplit(".", 1)[1] for c in CELLS}


def _cells(value: str) -> tuple[str, ...]:
    got = tuple(c for c in (x.strip() for x in str(value).split(",")) if c)
    bad = [c for c in got if c not in CELLS]
    if bad or not got:
        raise argparse.ArgumentTypeError(
            f"--g4-r1-0-read-minimal-cells: choose from {','.join(CELLS)} (got {value!r})")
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
    return ""


def minimal_drop(t, args: dict, classes: Iterable[str]) -> list:

    classes, req, one_of = tuple(classes), set(t.required), flat_one_of(t)
    return [k for k in args if k in t.props and k not in req and k not in one_of
            and cell_class(t, k, t.props[k]) in classes]


@hook
class G4R10ReadMinimal(gates.Gate):
    name, flag, order = "g4_r1_0_read_minimal", "g4_r1_0_read_minimal", 21

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, "g4_r1_0_read_minimal", False))

    def __init__(self, args, sample):
        super().__init__(args, sample)
        cells = tuple(getattr(args, "g4_r1_0_read_minimal_cells", None) or CELLS)
        self.classes = tuple(CLASS_OF_CELL[c] for c in cells)

    def rewrite(self, gate, call):
        t = self.tool(gate, call)
        args = call.arguments
        if t is None or t.kind != "read" or t.required or not isinstance(args, dict) or not args:
            return None
        if gates.INFO_CUE.search(self.text) or gates.RETRACT_CUE.search(self.text):
            return None
        if t.real not in gates.Catalog.of(gate).sources:
            return None
        drop = set(minimal_drop(t, args, self.classes))
        if not drop:
            return None
        return call.model_copy(update={"arguments": {k: v for k, v in args.items() if k not in drop}})
