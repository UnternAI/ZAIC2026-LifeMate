from __future__ import annotations

import argparse
import copy
from collections import Counter
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from dataclasses import field
from functools import lru_cache
from pathlib import Path
from typing import Any
from typing import Callable
from typing import Iterator

REPO = Path(__file__).resolve().parents[1]
WORKSPACE = REPO.parent


MANIFEST = "manifest.json"


NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
APP_ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)+$")
MAX_FULL_NAME = 64
RESERVED_TOOLS = frozenset({"name", "session", "state"})

FREE_TEXT_KEYS = frozenset(
    {"address", "body", "content", "dropoff", "expression", "label", "location", "name", "note", "pickup", "subject", "title"}
)
EXACT_NAME_TOKENS = frozenset({"id", "ids", "code", "phone", "email", "url", "sku", "number", "no"})
ID_NAME_TOKENS = EXACT_NAME_TOKENS | {"plate", "ma", "sdt", "otp"}
FREE_TEXT_WORDS = frozenset({"note", "notes", "description", "message", "comment", "comments", "reason", "title", "address", "remark", "remarks"})
CODE_NAME_TOKENS = frozenset({"ma", "code", "id"})

DATE_PARAM = re.compile(r"(^|_)(date|time|start|end|due|deadline|until|from|to|at|when|schedule|datetime)(_|$)", re.I)
NAME_KEY = re.compile(r"^(?:name|title|full_name|display_name|name_vi)$|_(?:name|title)$")


@lru_cache(maxsize=1)
def _dict_words() -> frozenset[str]:
    try:
        return frozenset(w.strip().lower() for w in DICT_WORDS.read_text(encoding="utf-8", errors="ignore").split())
    except OSError:
        return frozenset()


def _stems(t: str) -> list[str]:
    out = [t]
    for suf, rep in (("ies", "y"), ("es", ""), ("s", ""), ("ed", ""), ("ed", "e"), ("ing", ""), ("ing", "e"), ("er", ""), ("ers", "")):
        if t.endswith(suf) and len(t) - len(suf) >= 2:
            out.append(t[: -len(suf)] + rep)
    return out


def _in_dict(t: str) -> bool:
    words = _dict_words()
    if any(s in words for s in _stems(t)):
        return True

    return any(t[:i] in words and any(s in words for s in _stems(t[i:])) for i in range(3, len(t) - 2))


def token_kind(t: str) -> str:

    if t.isdigit() or t in EN_ALLOW:
        return "en"
    shaped = VI_SYLLABLE.fullmatch(t) is not None
    if not _in_dict(t):
        return "vi" if shaped else "en"
    return "ambiguous" if shaped and t not in EN_COMMON else "en"


def name_verdict(name: str) -> tuple[str, list[str]]:

    tokens = [t for t in re.split(r"[_\W]+", name.lower()) if t]
    kinds = [token_kind(t) for t in tokens]
    vi = [t for t, k in zip(tokens, kinds) if k == "vi"]
    amb = [t for t, k in zip(tokens, kinds) if k == "ambiguous"]
    has_en = "en" in kinds
    if not vi and (has_en or not amb):
        return "en", []
    if not vi:
        return "unsure", amb
    return ("mixed" if has_en else "vi"), vi + amb


def newest_version(family_dir: Path) -> Path | None:
    vs = [p for p in family_dir.iterdir() if p.is_dir() and re.fullmatch(r"v\d+", p.name)]
    return max(vs, key=lambda p: int(p.name[1:])) if vs else None


def families_of(root: Path, only: list[str] | None = None) -> dict[str, Path]:
    packs = root / "packs"
    out = {}
    for d in sorted(p for p in packs.iterdir() if p.is_dir()) if packs.is_dir() else []:
        if only and d.name not in only:
            continue
        v = newest_version(d)
        if v is not None:
            out[d.name] = v
    return out


def read_pack(pack: Path) -> dict[str, bytes]:

    out = {}
    for p in sorted(pack.rglob("*")):
        rel = p.relative_to(pack).as_posix()
        if p.is_file() and rel != MANIFEST:
            out[rel] = p.read_bytes()
    return out


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def files_sha256(files: dict[str, bytes] | dict[str, str]) -> str:

    pairs = sorted((rel, v if isinstance(v, str) else sha256(v)) for rel, v in files.items())
    data = json.dumps([list(p) for p in pairs], sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode("utf-8"))


def dump(obj: Any) -> bytes:
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def load_json(data: bytes | str | Path) -> Any:
    if isinstance(data, Path):
        data = data.read_bytes()
    return json.loads(data)


class RenameError(ValueError):
    ...


@dataclass
class AppMap:


    old: str
    new: str
    tools: dict[str, str] = field(default_factory=dict)
    params: dict[str, dict[str, str]] = field(default_factory=dict)
    collections: dict[str, str] = field(default_factory=dict)
    fields: dict[str, str] = field(default_factory=dict)
    enums: dict[str, str] = field(default_factory=dict)
    enums_by: dict[str, dict[str, str]] = field(default_factory=dict)

    def tool(self, t: str) -> str:
        return self.tools.get(t, t)

    def param(self, t: str, p: str) -> str:
        return self.params.get(t, {}).get(p, p)

    def collection(self, c: str) -> str:
        return self.collections.get(c, c)

    def field_(self, f: str) -> str:
        return self.fields.get(f, f)

    def value_map(self, owner: str | None) -> dict[str, str]:

        return self.enums_by.get(owner, self.enums) if owner is not None else self.enums

    def enum(self, values: Any, v: Any, owner: str | None = None) -> Any:

        table = self.value_map(owner)
        if not values or not table:
            return v
        if isinstance(v, list):
            return [self.enum(values, x, owner) for x in v]
        return table.get(v, v) if isinstance(v, str) and v in values else v

    def all_values(self) -> dict[str, str]:

        seen: dict[str, set[str]] = {}
        for table in (self.enums, *self.enums_by.values()):
            for k, v in table.items():
                seen.setdefault(k, set()).add(v)
        return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}

    def renamed(self) -> bool:
        return self.new != self.old or bool(self.tools or self.params or self.collections or self.fields or self.enums or self.enums_by)


def owner_enums(spec: dict) -> dict[str, set[str]]:

    out: dict[str, set[str]] = {}
    for c in spec["collections"]:
        for f in c["fields"]:
            if f.get("enum"):
                out.setdefault(f["name"], set()).update(f["enum"])
    for t in spec["tools"]:
        for p in t["params"]:
            if p.get("enum"):
                out.setdefault(p["name"], set()).update(p["enum"])
    return out


def app_enums(spec: dict) -> list[tuple[str, ...]]:

    out = [tuple(f["enum"]) for c in spec["collections"] for f in c["fields"] if f.get("enum")]
    return out + [tuple(p["enum"]) for t in spec["tools"] for p in t["params"] if p.get("enum")]


def _tokens(name: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name).lower())


def identifier_like(name: str) -> bool:
    tokens = _tokens(name)
    joined = f"_{'_'.join(tokens)}_"
    return bool(set(tokens) & ID_NAME_TOKENS) or any(f"_{p}_" in joined for p in ID_NAME_PHRASES)


def _free_ish(p: dict) -> bool:
    return p.get("type") == "string" and not p.get("enum") and not p.get("format") and not p.get("x_ref_collection")


def _lint_free_text(p: dict, name: str) -> bool:

    if not _free_ish(p) or p.get("fuzzy"):
        return False
    tokens = set(name.lower().split("_"))
    world = not (tokens & EXACT_NAME_TOKENS) and bool(tokens & FREE_TEXT_WORDS)
    return world or not identifier_like(name)


def code_like(name: str, description: str) -> bool:
    return bool(CODE_NAME_TOKENS & set(_tokens(name))) or bool(CODE_DESCRIPTION.search(description or ""))


def fuzzy_only_fields(spec: dict) -> set[tuple[str, str]]:

    sources: dict[tuple[str, str], list[bool]] = {}
    for t in spec["tools"]:
        if t["kind"] != "write":
            continue
        e = t["effect"]
        col = e.get("booking_collection") if e["kind"] == "book" else e["collection"]
        fuzzy = {p["name"]: bool(p.get("fuzzy")) for p in t["params"]}
        for fld, src in (e.get("field_map") or {}).items():
            sources.setdefault((col, fld), []).append(fuzzy.get(src, False))
    return {k for k, flags in sources.items() if flags and all(flags)}


IDENT = re.compile(r"[A-Za-z0-9_]+")
DOTTED = re.compile(r"(?<![A-Za-z0-9_.])([a-z][a-z0-9_]*)\.([a-z][a-z0-9_]*)(?![A-Za-z0-9_])")


class Names:


    def __init__(self, apps: dict[str, dict], maps: dict[str, AppMap]):
        self.apps = apps
        self.maps = maps
        self.tool_app = {}
        for a, spec in apps.items():
            for t in spec["tools"]:
                self.tool_app.setdefault(t["name"], set()).add(a)

        table: dict[str, set[str]] = {}
        for a, m in maps.items():
            pairs = [(a, m.new), *m.tools.items(), *m.collections.items(), *m.fields.items()]
            pairs += [kv for ps in m.params.values() for kv in ps.items()]
            for old, new in pairs:
                if old != new:
                    table.setdefault(old, set()).add(new)
        self.prose_table = {k: next(iter(v)) for k, v in table.items() if len(v) == 1}
        self.ambiguous = {k: sorted(v) for k, v in table.items() if len(v) > 1}
        values: dict[str, set[str]] = {}
        for m in maps.values():
            for old, new in m.all_values().items():
                values.setdefault(old, set()).add(new)
        self.enum_table = {k: next(iter(v)) for k, v in values.items() if len(v) == 1}


    def param_enum(self, full: str, p: str) -> tuple:
        a, t = self.split(full)
        tool = next((x for x in self.apps.get(a, {}).get("tools", ()) if x["name"] == t), None)
        prm = next((x for x in (tool or {}).get("params", ()) if x["name"] == p), None)
        return tuple((prm or {}).get("enum") or ())

    def field_enum(self, a: str, f: str, collection: str | None = None) -> tuple:

        out: list = []
        for c in self.apps.get(a, {}).get("collections", ()):
            if collection is not None and c["name"] != collection:
                continue
            for x in c["fields"]:
                if x["name"] == f and x.get("enum"):
                    out += [v for v in x["enum"] if v not in out]
        return tuple(out)

    def enum_param(self, full: str, p: str, v: Any) -> Any:
        a, _ = self.split(full)
        return self.maps[a].enum(self.param_enum(full, p), v, p) if a in self.maps else v

    def enum_field(self, a: str, f: str, v: Any, collection: str | None = None) -> Any:
        return self.maps[a].enum(self.field_enum(a, f, collection), v, f) if a in self.maps else v

    def enum_prose(self, text: str, a: str, owner: str | None = None, values: Any = ()) -> str:

        if not isinstance(text, str) or a not in self.maps:
            return text
        m = self.maps[a]
        if owner is not None:
            table = {k: v for k, v in m.value_map(owner).items() if k in set(values)}
            return IDENT.sub(lambda x: table.get(x.group(0), x.group(0)), text) if table else text
        table = m.all_values()
        if not table:
            return text


        return IDENT.sub(tok, text)


    def app(self, a: str) -> str:
        return self.maps[a].new if a in self.maps else a

    def split(self, full: str) -> tuple[str, str]:
        a, _, t = full.partition(".")
        return a, t

    def full(self, full: str) -> str:
        a, t = self.split(full)
        if a not in self.maps or not t:
            return full
        return f"{self.maps[a].new}.{self.maps[a].tool(t)}"

    def param(self, full: str, p: str) -> str:
        a, t = self.split(full)
        return self.maps[a].param(t, p) if a in self.maps else p

    def collection(self, a: str, c: str) -> str:
        return self.maps[a].collection(c) if a in self.maps else c

    def field_(self, a: str, f: str) -> str:
        return self.maps[a].field_(f) if a in self.maps else f


    def prose(self, text: str, app: str | None = None) -> str:

        if not isinstance(text, str):
            return text

        def dotted(m: re.Match) -> str:
            a, t = m.group(1), m.group(2)
            if a in self.maps and t in self.tool_set(a):
                return self.full(f"{a}.{t}")
            return m.group(0)

        text = DOTTED.sub(dotted, text)

        def tok(m: re.Match) -> str:
            w = m.group(0)
            if "_" not in w and w not in self.maps:
                return w
            if app in self.maps:
                ctx = self._in_app(app, w)
                if ctx is not None:
                    return ctx
            return self.prose_table.get(w, w)

        return IDENT.sub(tok, text)

    def tool_set(self, a: str) -> set[str]:
        return {t["name"] for t in self.apps.get(a, {}).get("tools", ())}

    def _in_app(self, a: str, w: str) -> str | None:
        m = self.maps[a]
        if w == a:
            return m.new
        for table in (m.tools, m.collections, m.fields):
            if w in table:
                return table[w]
        news = {ps[w] for ps in m.params.values() if w in ps}
        return next(iter(news)) if len(news) == 1 else None

    def message(self, text: str, a: str) -> str:

        if not isinstance(text, str) or a not in self.maps:
            return text
        m = self.maps[a]
        table = {**m.all_values(), **m.fields, **m.collections, **{k: v for ps in m.params.values() for k, v in ps.items()}, **m.tools}
        return IDENT.sub(lambda x: table.get(x.group(0), x.group(0)), self.prose(text, a))

    def string(self, s: str) -> str:

        if not isinstance(s, str):
            return s
        if s in self.maps:
            return self.app(s)
        if s in self.enum_table:
            return self.enum_table[s]
        a, t = self.split(s)
        if a in self.maps and t in self.tool_set(a):
            return self.full(s)
        return self.prose(s)


def _rekey(d: dict, f: Callable[[str], str]) -> dict:
    return {f(k): v for k, v in d.items()}


def map_app(spec: dict, n: Names) -> dict:
    a = spec["app_id"]
    m = n.maps[a]
    out = copy.deepcopy(spec)
    out["app_id"] = m.new
    def prose(text: str, owner: str | None = None, values: Any = ()) -> str:
        text = n.prose(text, a)
        return n.enum_prose(text, a, owner, values) if owner is not None else n.enum_prose(text, a)

    out["description"] = prose(out["description"])
    for c in out["collections"]:
        c["name"] = m.collection(c["name"])
        c["description"] = prose(c.get("description", ""))
        for f in c["fields"]:
            old_f = f["name"]
            f["name"] = m.field_(old_f)
            if f.get("enum"):
                f["description"] = prose(f.get("description", ""), old_f, f["enum"])
                f["enum"] = [m.value_map(old_f).get(v, v) for v in f["enum"]]
            else:
                f["description"] = prose(f.get("description", ""))
            if f.get("ref_collection"):
                f["ref_collection"] = m.collection(f["ref_collection"])
    for t in out["tools"]:
        old = t["name"]
        t["name"] = m.tool(old)
        t["description"] = prose(t["description"])
        t["returns"] = prose(t["returns"])
        names = {p["name"] for p in t["params"]}
        for p in t["params"]:
            old_p = p["name"]
            if p.get("enum"):
                p["description"] = prose(p["description"], old_p, p["enum"])
                p["enum"] = [m.value_map(old_p).get(v, v) for v in p["enum"]]
            else:
                p["description"] = prose(p["description"])
            if p.get("x_ref_collection"):
                p["x_ref_collection"] = m.collection(p["x_ref_collection"])
            if p.get("one_of_group") in names:
                p["one_of_group"] = m.param(old, p["one_of_group"])
            p["name"] = m.param(old, p["name"])
        e = t["effect"]
        written = e.get("booking_collection") if e["kind"] == "book" else e.get("collection")
        resource = e.get("collection")
        for k in ("collection", "booking_collection"):
            if e.get(k):
                e[k] = m.collection(e[k])
        for k in ("id_param", "delta_param"):
            if e.get(k):
                e[k] = m.param(old, e[k])
        for k in ("counter_field", "capacity_field"):
            if e.get(k):
                e[k] = m.field_(e[k])
        for flt in e.get("filters") or ():
            flt["param"] = m.param(old, flt["param"])
            flt["field"] = m.field_(flt["field"])
        if e.get("field_map"):
            e["field_map"] = {m.field_(k): _map_source(v, old, k, written, a, n) for k, v in e["field_map"].items()}
        if e.get("require"):
            e["require"] = {m.field_(k): n.enum_field(a, k, v, resource) for k, v in e["require"].items()}
    return out


def _map_source(v: str, tool: str, fld: str, collection: str | None, a: str, n: Names) -> str:

    v = str(v)
    if v.startswith("@const:"):
        raw = v[len("@const:") :]
        try:
            value, quoted = json.loads(raw), True
        except ValueError:
            value, quoted = raw, False
        mapped = n.enum_field(a, fld, value, collection)
        if mapped == value:
            return v
        return "@const:" + (json.dumps(mapped, ensure_ascii=False) if quoted else str(mapped))
    return v if v.startswith("@") else n.maps[a].param(tool, v)


def map_family(doc: dict, n: Names) -> dict:
    out = copy.deepcopy(doc)
    for entry in out.get("apps", ()):
        kind = entry.get("kind") or {}
        if kind.get("id") in n.maps:
            kind["id"] = n.app(kind["id"])
        for k in ("domain", "purpose"):
            if isinstance(kind.get(k), str):
                kind[k] = n.prose(kind[k])
        if isinstance(kind.get("capabilities"), list):
            kind["capabilities"] = [n.prose(x) for x in kind["capabilities"]]
    return out


def map_links(doc: list, n: Names) -> list:
    out = []
    for link in doc:
        link = dict(link)
        src_app = n.split(link["source_tool"])[0]
        link["source_path"] = n.path(src_app, link["source_path"])
        link["target_param"] = n.param(link["target_tool"], link["target_param"])
        link["source_tool"] = n.full(link["source_tool"])
        link["target_tool"] = n.full(link["target_tool"])
        out.append(link)
    return out


def map_world(doc: dict, n: Names) -> dict:
    out = copy.deepcopy(doc)
    ents = {}
    for a, cols in doc.get("entities", {}).items():
        ents[n.app(a)] = {
            n.collection(a, c): [
                {(k if k == "id" else n.field_(a, k)): (v if k == "id" else n.enum_field(a, k, v, c)) for k, v in row.items()}
                for row in rows
            ]
            for c, rows in cols.items()
        }
    out["entities"] = ents
    groups = []
    for g in doc.get("confusable_groups", ()):
        g = dict(g)
        a = g["app"]
        g["app"] = n.app(a)
        g["collection"] = n.collection(a, g["collection"])
        g["distinguishing_fields"] = [n.field_(a, f) for f in g.get("distinguishing_fields", ())]
        groups.append(g)
    if "confusable_groups" in doc:
        out["confusable_groups"] = groups
    return out


def _map_calls(calls: list, n: Names, old_tools: list[str] | None = None, codes: dict | None = None) -> list:

    old_tools = [c["tool"] for c in calls] if old_tools is None else old_tools
    out = []
    for c in calls:
        c = copy.deepcopy(c)
        args = {}
        for k, ref in c.get("args", {}).items():
            ref = dict(ref)
            step = ref.get("step")
            if ref.get("kind") != "context" and ref.get("path") and isinstance(step, int) and 0 <= step < len(old_tools):
                ref["path"] = n.path(n.split(old_tools[step])[0], ref["path"])
            if "literal" in ref:
                new_lit = n.enum_param(c["tool"], k, ref["literal"])
                if codes is not None and isinstance(ref["literal"], str) and new_lit != ref["literal"]:
                    codes[ref["literal"]] = new_lit
                ref["literal"] = new_lit
            args[n.param(c["tool"], k)] = ref
        c["args"] = args
        c["tool"] = n.full(c["tool"])
        out.append(c)
    return out


DATA_KEYS = frozenset({"literal", "value", "expr", "result", "enum", "require", "id_prefix", "ids", "current_time", "city", "user_profile"})

IDENT_SHAPED = re.compile(r"^[A-Za-z0-9_.\[\]@-]+$")


def _walk(obj: Any, keys: tuple = ()) -> Iterator[tuple[tuple, str, bool]]:
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield keys, k, True
            yield from _walk(v, (*keys, k))
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v, keys)
    elif isinstance(obj, str):
        yield keys, obj, False


def current_names(apps: list[dict]) -> set[str]:
    out = set()
    for s in apps:
        out.add(s["app_id"])
        for c in s["collections"]:
            out.add(c["name"])
            out |= {f["name"] for f in c["fields"]}
        for t in s["tools"]:
            out |= {t["name"], f"{s['app_id']}.{t['name']}"}
            out |= {p["name"] for p in t["params"]}
    return out


@lru_cache(maxsize=4)
def train_names(path: str) -> tuple[frozenset[str], frozenset[str]]:
    cat = load_json(Path(path))
    apps = frozenset(a["id"] for a in cat["apps"])
    tools = frozenset(t["name"] for a in cat["apps"] for t in a.get("tools", ()))
    return apps, tools


def authored_app_ids(roots_dir: Path, skip: set[Path]) -> dict[str, set[str]]:

    out: dict[str, set[str]] = {}
    for root in sorted(p for p in roots_dir.iterdir() if p.is_dir() and (p / "packs").is_dir()):
        if root.resolve() in skip:
            continue
        for fam, pack in families_of(root).items():
            for spec_path in (pack / "apps").glob("*.json"):
                try:
                    out.setdefault(load_json(spec_path)["app_id"], set()).add(fam)
                except (OSError, ValueError, KeyError, TypeError):
                    continue
    return out


@dataclass
class FamilyResult:
    family: str
    src_pack: Path
    files: dict[str, bytes]
    changed: list[str]
    names: Names
    maps: dict[str, AppMap]
    map_bytes: bytes
    notes: list[str]


def map_topup_plan(doc: dict, n: Names, dst_pack: Path) -> dict:

    role_app = {}
    for role, entry in (doc.get("apps") or {}).items():
        if isinstance(entry, dict) and entry.get("app_id") in n.maps:
            role_app[role] = entry["app_id"]

    def app_of(tool: str, role: str | None) -> str | None:
        if "." in tool:
            return n.split(tool)[0]
        if role in role_app and tool in n.tool_set(role_app[role]):
            return role_app[role]
        apps = n.tool_app.get(tool, set())
        return next(iter(apps)) if len(apps) == 1 else None

    def walk(x: Any, role: str | None, ctx: dict) -> Any:
        if isinstance(x, list):
            return [walk(v, role, ctx) for v in x]
        if isinstance(x, str):
            return n.string(x)
        if not isinstance(x, dict):
            return x
        here = dict(ctx)
        for k in ("tool", "read"):
            if isinstance(x.get(k), str):
                a = app_of(x[k], role)
                if a:
                    here[k] = (a, x[k] if "." not in x[k] else n.split(x[k])[1])
        out = {}
        for k, v in x.items():
            sub_role = k if k in ROLES else role
            if k == "app_id" and isinstance(v, str):
                out[k] = n.app(v)
            elif k in ("tool", "read") and k in here and isinstance(v, str):
                a, t = here[k]
                out[k] = n.full(v) if "." in v else n.maps[a].tool(t)
            elif k == "param" and "tool" in here and isinstance(v, str):
                a, t = here["tool"]
                out[k] = n.maps[a].param(t, v)
            elif k == "path" and isinstance(v, str) and ("read" in here or "tool" in here):
                a = (here.get("read") or here["tool"])[0]
                out[k] = n.path(a, v)
            else:
                out[k] = walk(v, sub_role, here)
        return out

    out = walk(doc, None, {})
    out["pack"] = str(dst_pack)
    out["renamed_from"] = doc.get("pack")
    return out


def _git_rev(path: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _read_deny(path: Path | None) -> set[str]:
    if path is None:
        return set()
    text = path.read_text(encoding="utf-8")
    try:
        doc = json.loads(text)
        return {str(x) for x in (doc if isinstance(doc, list) else doc.get("names", []))}
    except ValueError:
        return {line.strip() for line in text.splitlines() if line.strip() and not line.startswith("#")}


def _counts(maps: dict[str, AppMap]) -> dict[str, int]:
    return {
        "apps": sum(m.new != m.old for m in maps.values()),
        "tools": sum(len(m.tools) for m in maps.values()),
        "params": sum(len(ps) for m in maps.values() for ps in m.params.values()),
        "collections": sum(len(m.collections) for m in maps.values()),
        "fields": sum(len(m.fields) for m in maps.values()),
        "enum_values": sum(len(m.all_values()) for m in maps.values()),
    }


def _map_strings(x: Any, n: Names) -> Any:
    if isinstance(x, dict):
        return {k: _map_strings(v, n) for k, v in x.items()}
    if isinstance(x, list):
        return [_map_strings(v, n) for v in x]
    return n.string(x) if isinstance(x, str) else x


def app_names(spec: dict) -> dict[str, list[tuple[str, str]]]:

    return {
        "app": [("", spec["app_id"])],
        "tools": [("", t["name"]) for t in spec["tools"]],
        "params": [(t["name"], p["name"]) for t in spec["tools"] for p in t["params"]],
        "collections": [("", c["name"]) for c in spec["collections"]],
        "fields": [("", f) for f in dict.fromkeys(f["name"] for c in spec["collections"] for f in c["fields"])],
    }


def app_verdicts(names: dict[str, list[tuple[str, str]]]) -> dict[str, list[tuple[str, str, str, list[str]]]]:

    vi_tokens: set[str] = set()
    for v in names.values():
        for _, x in v:
            verdict, toks = name_verdict(x)
            if verdict in ("vi", "mixed"):
                vi_tokens |= set(toks)
    out: dict[str, list] = {}
    for k, v in names.items():
        out[k] = []
        for s, x in v:
            verdict, toks = name_verdict(x)
            if verdict == "en":
                shared = [t for t in re.split(r"[_\W]+", x.lower()) if t in vi_tokens and token_kind(t) != "en"]
                if shared:
                    verdict, toks = "mixed", shared
            if verdict != "en":
                out[k].append((s, x, verdict, toks))
    return out


def gap_english() -> Callable[[str], bool]:

    import importlib.util

    spec = importlib.util.spec_from_file_location("authored_gap_report", Path(__file__).with_name("authored_gap_report.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.english_name


def cmd_names(args: argparse.Namespace) -> int:
    for root in args.root:
        out, failing = names_measure(root.resolve(), args.families)
        print(f"{root}: " + ", ".join(f"{k} {v['english']} % of {v['n']}" for k, v in out.items()))
        if args.top:
            print("  failing: " + ", ".join(f"{n} x{c}" for n, c in failing.most_common(args.top)))
    return 0


def map_result(res: Any, a: str, n: Names) -> Any:
    if not isinstance(res, dict) or a not in n.maps:
        return res
    m = n.maps[a]
    cols = {c["name"] for c in n.apps[a]["collections"]}

    def row(r: Any, col: str | None) -> Any:
        if not isinstance(r, dict):
            return r
        return {(k if k == "id" else m.field_(k)): (v if k == "id" else n.enum_field(a, k, v, col)) for k, v in r.items()}

    out = {}
    for k, v in res.items():
        if k == "item":
            out[k] = row(v, None)
        elif k == "message":
            out[k] = n.message(v, a)
        elif k in cols:
            out[m.collection(k)] = [row(r, k) for r in v] if isinstance(v, list) else v
        else:
            out[k] = v
    return out


ASK_TOOL = "sys.ask_missing_info"


def map_calls_report(calls: list, n: Names) -> list:
    out = []
    for c in calls:
        a = n.split(c.get("name", ""))[0]
        if c.get("name") == ASK_TOOL:
            args = dict(c.get("arguments") or {})
            tool = args.get("tool_name")
            if isinstance(tool, str):
                args["params"] = [n.param(tool, x) for x in args.get("params") or []]
                args["tool_name"] = n.full(tool)
            out.append({**c, "arguments": args})
            continue
        out.append(
            {
                **c,
                "name": n.full(c.get("name", "")),
                "arguments": {n.param(c.get("name", ""), k): n.enum_param(c.get("name", ""), k, v) for k, v in (c.get("arguments") or {}).items()},
                "result": map_result(c.get("result"), a, n),
            }
        )
    return out


def map_diff(diff: dict, n: Names) -> dict:
    out = {}
    for a, cols in (diff or {}).items():
        out[n.app(a)] = {
            n.collection(a, c): {
                **v,
                "patched": {i: {n.field_(a, k): [n.enum_field(a, k, x, c) for x in pair] if isinstance(pair, list) else pair for k, pair in fs.items()} for i, fs in (v.get("patched") or {}).items()},
            }
            for c, v in cols.items()
        }
    return out


def _first_diff(a: Any, b: Any, path: str = "") -> str | None:
    if type(a) is not type(b):
        return f"{path or '<root>'}: {str(a)[:120]!r} != {str(b)[:120]!r}"
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                return f"{path}.{k}: only in {'source' if k in a else 'copy'}"
            d = _first_diff(a[k], b[k], f"{path}.{k}")
            if d:
                return d
        return None
    if isinstance(a, list):
        if len(a) != len(b):
            return f"{path}: {len(a)} != {len(b)} items"
        for i, (x, y) in enumerate(zip(a, b)):
            d = _first_diff(x, y, f"{path}[{i}]")
            if d:
                return d
        return None
    return None if a == b else f"{path}: {str(a)[:120]!r} != {str(b)[:120]!r}"


def compare_slot(src: dict, dst: dict, fwd: Names, same: Names) -> tuple[bool, str]:

    ss, ds = src.get("sessions") or [], dst.get("sessions") or []
    if len(ss) != len(ds):
        return False, f"{len(ss)} session(s) in the source, {len(ds)} in the copy"
    for k in ("flow", "twin", "cell"):
        if src.get(k) != dst.get(k):
            return False, f"{k}: {src.get(k)!r} != {dst.get(k)!r}"
    calls = 0
    for i, (a, b) in enumerate(zip(ss, ds)):
        renamed = frozenset(v for m in fwd.maps.values() for v in m.all_values().values())
        want = map_session(a, fwd, renamed)
        got = map_session(b, same, renamed)
        d = _first_diff(want, got, f"sessions[{i}]")
        if d:
            return False, d
        calls += len(a.get("calls") or [])
    return True, f"{len(ss)} session(s), {calls} call(s): calls, results, history and expected diff equal after mapping"


if __name__ == "__main__":
    sys.exit(main(sys.argv))
