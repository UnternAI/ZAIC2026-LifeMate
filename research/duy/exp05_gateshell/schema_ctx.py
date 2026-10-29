from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterator, Optional

import gs_common
from codemode import example_value as _leaf_value
from lifemate import CatalogTool, _param_schema

from gs_registry import EpisodeHook, flags, hook

MIN_REPEAT = 3
MIN_REPEAT_ISO = 3
MIN_CHARS = 20
FILLER_TYPES = ("integer", "number")


def _source(v: dict) -> str:

    m = _SRC.search(v.get("description") or "")
    return m.group(1) if m and "." in m.group(1) else str(v["x-ref"])


def _number(v: dict, t: str):

    lo = v.get("minimum")
    if lo is None:
        lo = math.floor(v["exclusiveMinimum"]) + 1 if "exclusiveMinimum" in v else 1
    hi = v.get("maximum")
    if hi is None and "exclusiveMaximum" in v:
        hi = math.ceil(v["exclusiveMaximum"]) - 1
    x = min(lo, hi) if hi is not None else lo
    return int(x) if t == "integer" else float(x)


def example_args(spec: dict) -> dict:

    ps = spec.get("parameters") or {}
    props = ps.get("properties") or {}
    keys = list(ps.get("required") or [])
    if ps.get("x-one-of"):
        first = ps["x-one-of"][0]
        keys += [k for k in (first if isinstance(first, list) else [first]) if k not in keys]
    return {k: example_value(k, props.get(k, {})) for k in keys}


def wants_example(spec: dict, mode: str) -> bool:
    kind = spec.get("kind", "")
    return kind == "read" if mode == "reads" else (mode == "all" and kind != "meta")


def _join(desc: str, extra: str) -> str:
    desc = desc.rstrip()
    if not desc:
        return extra
    return desc + (" " if desc[-1] in ".!?:;" else ". ") + extra


_SPLIT = re.compile(r"(\.\s+|;\s*)")


def param_texts(spec: dict) -> Iterator[tuple[Optional[str], str]]:

    for p in ((spec.get("parameters") or {}).get("properties") or {}).values():
        while isinstance(p, dict):
            if p.get("description"):
                yield p.get("type"), p["description"]
            p = p.get("items") if p.get("type") == "array" else None


def _bases(d: str) -> Iterator[str]:
    for i, seg in enumerate(_SPLIT.split(d)):
        if i % 2 == 0:
            m = _TAIL.search(seg)
            yield (seg[:m.start()] if m else seg).strip()


class Tagger:


    def _iso(self, d: str) -> str:
        return d.replace(self.iso, ISO_TAG) if self.iso else d

    def apply(self, d: str, t: Optional[str]) -> str:
        d = self._iso(d)
        if self.bases and t in FILLER_TYPES:
            parts = _SPLIT.split(d)
            for i in range(0, len(parts), 2):
                m = _TAIL.search(parts[i])
                base = (parts[i][:m.start()] if m else parts[i]).strip()
                if base in self.bases:
                    parts[i] = parts[i].replace(base, self.bases[base], 1)
            d = "".join(parts)
        return d

    def legend(self) -> list[str]:
        return ([f"- {ISO_TAG}: {self.iso}"] if self.iso else []) + [f"- {tag}: {b}" for b, tag in self.bases.items()]

    def legend_text(self) -> str:
        lines = self.legend()
        return LEGEND_TITLE + "\n" + "\n".join(lines) if lines else ""


@dataclass
class Ctx:

    examples: str = "off"
    sdm: int = 0
    tagger: Optional[Tagger] = None


class SchemaCtxTool(CatalogTool):


    ctx: Any = None

    @property
    def openai_schema(self) -> dict:
        return render_schema(self.name, self.spec, self.ctx)


def make_ctx(specs: list[dict], examples: str, sdm: int) -> Ctx:
    return Ctx(examples, sdm, Tagger(specs, sdm) if sdm >= 2 else None)


def json_visible(args) -> bool:

    return getattr(args, "tool_format", "json") == "json" and getattr(args, "action_mode", "json") != "code"


@hook
class SchemaCtx(EpisodeHook):
    name = "schema_ctx"
    order = 40

    @classmethod
    def enabled(cls, args) -> bool:
        return getattr(args, "json_examples", "off") != "off" or getattr(args, "schema_sdm", 0) > 0

    def __init__(self, args, sample):
        super().__init__(args, sample)
        self.ctx: Optional[Ctx] = None
        self.n_tools = self.n_examples = 0


    def policy(self, text: str) -> str:
        legend = self.ctx.tagger.legend_text() if self.ctx and self.ctx.tagger else ""
        return text + "\n\n" + legend if legend else text

    def report(self) -> dict:
        tg = self.ctx.tagger if self.ctx else None
        return {"json_examples": getattr(self.args, "json_examples", "off"), "schema_sdm": getattr(self.args, "schema_sdm", 0),
                "applied": self.ctx is not None, "tools": self.n_tools, "examples": self.n_examples,
                "iso_tag": bool(tg and tg.iso), "tags": len(tg.bases) if tg else 0,
                "legend_chars": len(tg.legend_text()) if tg else 0}
