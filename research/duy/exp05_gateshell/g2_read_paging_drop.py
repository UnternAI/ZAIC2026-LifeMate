from __future__ import annotations

import re

import gs_common

from gates import Gate
from gs_registry import flags, hook


def flat_one_of(tool) -> set:
    return {p for grp in (tool.one_of or []) for p in (grp if isinstance(grp, list) else [grp])}


@hook
class G2ReadPagingDrop(Gate):
    name, order = "g2_read_paging_drop", 25

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, "g2_read_paging_drop", False))

    def rewrite(self, gate, call):
        t = gate.catalog.get(call.name)
        args = call.arguments
        if t is None or t.kind != "read" or not isinstance(args, dict) or not args:
            return None
        if RECENT_COUNT.search(self.text):
            return None
        one_of = flat_one_of(t)
        drop = []
        for k in args:
            p = t.props.get(k)
            if (k in PAGING and isinstance(p, dict) and k not in t.required and k not in one_of
                    and p.get("type") == "integer" and "enum" not in p and not p.get("x-ref")):
                drop.append(k)
        if not drop:
            return None
        rest = {k: v for k, v in args.items() if k not in drop}
        return call.model_copy(update={"arguments": rest})
