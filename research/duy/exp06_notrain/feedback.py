from __future__ import annotations

import difflib
import json
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Iterator, Optional

ASK = "sys.ask_missing_info"
SEP = "__"
MAX_CHARS = 400
MAX_IDS = 5

EMPTY = (None, "", [], {})


def model_name(real: str) -> str:
    return real.replace(".", SEP)


def real_name(name: str) -> str:
    return name.replace(SEP, ".", 1) if SEP in name else name


def canon(args: Any) -> str:
    return json.dumps(args, ensure_ascii=False, sort_keys=True)


def toks(s: Any) -> set:
    return set(fold(s).split())


def ratio(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def name_sim(a: str, b: str) -> float:

    fa, fb = fold(a), fold(b)
    ta, tb = set(fa.split()), set(fb.split())
    return 0.5 * ratio(fa, fb) + 0.5 * (len(ta & tb) / len(ta) if ta else 0.0)


def akey(s: Any) -> str:

    return fold(s).replace(" ", "")


def split_name(name: str) -> tuple[str, str]:

    s = str(name or "").strip()
    for sep in (SEP, "."):
        if sep in s:
            a, _, t = s.partition(sep)
            return a, t
    return "", s


_DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DATETIME = re.compile(r"^(\d{4})-(\d{2})-(\d{2})T\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$")
_TIME = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$")


def _offset(genv) -> str:
    ct = str(((getattr(genv, "sample", None) or {}).get("context") or {}).get("current_time") or "")
    m = re.search(r"(Z|[+-]\d{2}:\d{2})$", ct)
    return m.group(1) if m else ""


def _ymd(s: str) -> Optional[tuple]:
    m = re.match(r"^\s*(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s)
    if m:
        y, mo, d = (int(x) for x in m.groups())
    else:
        m = re.match(r"^\s*(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", s)
        if not m:
            return None
        d, mo, y = (int(x) for x in m.groups())
    try:
        date(y, mo, d)
    except ValueError:
        return None
    return (y, mo, d), s[m.end():]


def fix_format(v: Any, fmt: str, offset: str = "") -> Optional[str]:
    if not isinstance(v, str):
        return None
    if fmt == "date":
        r = _ymd(v)
        return "%04d-%02d-%02d" % r[0] if r else None
    if fmt == "time":
        r = _hms(v[11:] if _DATETIME.match(v.strip()) else v)
        return "%02d:%02d" % r[0][:2] if r else None
    if fmt == "date-time":
        r = _ymd(v)
        if not r:
            return None
        t = _hms(r[1])
        if not t:
            return None
        m = re.search(r"(Z|[+-]\d{2}:?\d{2})\s*$", t[1])
        off = m.group(1) if m else offset
        if off and off != "Z" and ":" not in off:
            off = off[:3] + ":" + off[3:]
        return "%04d-%02d-%02dT%02d:%02d:%02d" % (r[0] + t[0]) + off
    return None


def value_ok(v: Any, p: dict) -> bool:

    t = p.get("type")
    ok_type = {"string": lambda x: isinstance(x, str),
               "integer": lambda x: isinstance(x, int) and not isinstance(x, bool),
               "number": lambda x: isinstance(x, (int, float)) and not isinstance(x, bool),
               "boolean": lambda x: isinstance(x, bool), "array": lambda x: isinstance(x, list),
               "object": lambda x: isinstance(x, dict)}.get(t, lambda x: True)
    if not ok_type(v):
        return False
    if p.get("enum") and not any(x == v and isinstance(x, bool) == isinstance(v, bool) for x in p["enum"]):
        return False
    if t in ("integer", "number"):
        if ("minimum" in p and v < p["minimum"]) or ("maximum" in p and v > p["maximum"]):
            return False
        if ("exclusiveMinimum" in p and v <= p["exclusiveMinimum"]) or \
                ("exclusiveMaximum" in p and v >= p["exclusiveMaximum"]):
            return False
    fmt = p.get("format")
    if fmt == "date" and not (isinstance(v, str) and _DATE.match(v)):
        return False
    if fmt == "date-time" and not (isinstance(v, str) and _DATETIME.match(v)):
        return False
    if fmt == "time" and not (isinstance(v, str) and _TIME.match(v)):
        return False
    if t == "array" and isinstance(p.get("items"), dict):
        return all(value_ok(x, p["items"]) for x in v)
    return True


def repair_value(v: Any, p: dict, offset: str = "") -> Optional[Any]:

    if v in EMPTY:
        return None
    t, enum = p.get("type"), p.get("enum")
    out = None
    if enum:
        fe = [fold(e) for e in enum]
        hit = [e for e, f in zip(enum, fe) if f and f == fold(v)]
        if not hit:
            hit = [e for e, f in zip(enum, fe) if f and len(f) >= 3 and re.search(rf"\b{re.escape(f)}\b", fold(v))]
            if len(hit) != 1:
                close = difflib.get_close_matches(fold(v), fe, n=2, cutoff=0.8)
                hit = [enum[fe.index(close[0])]] if len(close) == 1 else []
        out = hit[0] if len(hit) == 1 else None
    elif t == "integer":
        n = to_number(v)
        out = int(n) if n is not None and float(n).is_integer() else None
    elif t == "number":
        out = to_number(v)
    elif t == "boolean":
        f = fold(v) if not isinstance(v, bool) else ""
        out = True if f in _TRUE else False if f in _FALSE else None
    elif t == "string":
        if p.get("format"):
            out = fix_format(v, p["format"], offset)
        elif isinstance(v, list) and len(v) == 1 and isinstance(v[0], str):
            out = v[0]
    elif t == "array":
        it = p.get("items") if isinstance(p.get("items"), dict) else {}
        if not isinstance(v, list):
            v = [v]
        fixed = [x if value_ok(x, it) else repair_value(x, it, offset) for x in v]
        out = fixed if all(x is not None for x in fixed) else None
    return out if out is not None and out != v and value_ok(out, p) else None


def label_of(d: dict, skip: str = "") -> str:

    for pat in (r"name|title|label|subject", r"content|message|provider|text"):
        for k, v in d.items():
            if k not in ("id", skip) and isinstance(v, str) and v.strip() and re.search(pat, k):
                return v.strip()
    for k, v in d.items():
        if k not in ("id", skip) and isinstance(v, str) and v.strip() and len(v) <= 40 and " " in v.strip():
            return v.strip()
    return ""


@dataclass
class _Msg:
    head: str
    opts: list = field(default_factory=list)
    nxt: str = ""
    stop: str = ""
    param: Optional[str] = None
    bad: Any = None
    offered: list = field(default_factory=list)
    suggest: Any = None


class Feedback:


    def __init__(self, catalog: dict, max_chars: int = MAX_CHARS, max_ids: int = MAX_IDS):
        self.catalog = catalog
        self.max_chars, self.max_ids = max_chars, max_ids
        self.ask = model_name(ASK)
        self.blocks: dict[str, list[dict]] = {}
        self.episode: Optional[list] = None
        self.last: dict = {}


    def observe(self, real: str, args: Any, resp: Any) -> None:

        if self.episode is None:
            self.episode = []
        self.episode.append({"name": real, "arguments": args if isinstance(args, dict) else {}, "result": resp})


    @staticmethod
    def _turn(genv) -> Optional[int]:
        t = getattr(genv, "turn", None)
        return t if isinstance(t, int) and not isinstance(t, bool) else None


    def _resolve(self, name: str) -> tuple[list, str, list]:

        a, t = split_name(name)
        apps = {akey(x.real.split(".")[0]): x.real.split(".")[0] for x in self.catalog.values()}
        part = {n: x.real.split(".", 1)[1] if "." in x.real else x.real for n, x in self.catalog.items()}
        if a:
            app = apps.get(akey(a), "")
            if not app:
                return [], "", []
            mine = [n for n, x in self.catalog.items() if x.real.split(".")[0] == app]
            exact = [n for n in mine if akey(part[n]) == akey(t)]
            same = sorted((n for n in mine if self.catalog[n].real != ASK),
                          key=lambda n: (-name_sim(fold(t), part[n]), n))
            return exact[:1] if len(exact) == 1 else [], app, same
        exact = [n for n, x in self.catalog.items() if akey(x.real) == akey(t)]
        if len(exact) != 1:
            exact = [n for n, x in self.catalog.items() if x.real != ASK and akey(part[n]) == akey(t)]
        return exact if len(exact) == 1 else [], "", []


    @staticmethod
    def _ref_alts(tool, p: Optional[str] = None) -> list:

        groups = [g for g in (tool.one_of or []) if any(tool.props.get(q, {}).get("x-ref") for q in g)]
        if len(groups) < 2 or (p is not None and not any(p in g for g in groups)):
            return []
        return [q for g in groups for q in g if tool.props.get(q, {}).get("x-ref")]


    def _pairs(self, genv) -> Iterator[tuple]:

        hist = (getattr(genv, "sample", None) or {}).get("history") or []
        for turn in hist:
            for c, r in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
                yield c.get("name", ""), c.get("arguments") or {}, r, "history"
        log = self.episode if self.episode is not None else (getattr(getattr(genv, "env", None), "log", None) or [])
        for e in log:
            yield e.get("name", ""), e.get("arguments") or {}, e.get("result"), "episode"

    def seen_ids(self, ref: str, p: str, genv) -> list[tuple[str, str]]:

        app, _, coll = ref.partition(".")
        coll = coll or app
        seen = getattr(genv, "seen", set()) or set()
        out: dict[str, str] = {}

        def add(v, d: Optional[dict], skip: str = "id"):
            if isinstance(v, bool) or not isinstance(v, (str, int, float)):
                return
            s = str(v)
            if s in seen and (s not in out or not out[s]):
                out[s] = label_of(d, skip) if d else ""

        def walk(x, list_key, same_app):
            if isinstance(x, dict):
                if "id" in x and (list_key == coll or (list_key is None and same_app)):
                    add(x["id"], x)
                if p != "id" and p in x:
                    add(x[p], x, p)
                for k, v in x.items():
                    if isinstance(v, list):
                        for it in v:
                            walk(it, k, same_app)
                    elif isinstance(v, dict):
                        walk(v, k if k == coll else (None if list_key is None else "<nested>"), same_app)

        for n, a, r, _src in self._pairs(genv):
            if isinstance(r, dict) and r.get("ok", True):
                walk(r, None, n.split(".")[0] == app)
            t = self.catalog.get(model_name(n))
            if t is not None:
                for q, ps in t.props.items():
                    if ps.get("x-ref") == ref and q in a:
                        for v in (a[q] if isinstance(a[q], list) else [a[q]]):
                            add(v, None)
        return list(out.items())

    def rank(self, cands: list, bad: Any, request: str) -> list:
        rt = toks(request)
        fb = fold(bad) if bad not in EMPTY else ""

        def score(i_c):
            i, (cid, lab) = i_c
            s = 0.0
            if fb:
                fl = fold(lab)
                s = max(ratio(fb, fold(cid)), ratio(fb, fl))
                if fl and (fb in fl or fl in fb):
                    s = max(s, 0.9)
            lt = toks(lab)
            if lt and rt:
                s += 0.5 * len(lt & rt) / len(lt) + 0.01 * len(lt & rt)
            return (-s, i)

        return [c for _, c in sorted(enumerate(cands), key=score)]

    def sources(self, tool, p: str) -> list[str]:

        ps = tool.props.get(p, {})
        app, _, coll = str(ps.get("x-ref", "")).partition(".")
        reads = {n: t for n, t in self.catalog.items() if t.kind == "read"}
        named = [model_name(m) for m in re.findall(r"[a-z][a-z0-9_]*\.[a-z][a-z0-9_]*", ps.get("description") or "")]
        named = list(dict.fromkeys(n for n in named if n in reads))
        if named:
            return named[:2]
        ret = [n for n, t in reads.items()
               if t.real.split(".")[0] == app and str(t.spec.get("returns", "")).split("[")[0] == coll]
        return ret[:2] or [n for n, t in reads.items() if t.real.split(".")[0] == app][:2]


    def _fit(self, head: str, opts: list, nxt: str) -> str:
        def join(h, o):
            return PREFIX + " ".join(x for x in (h, o, nxt) if x)
        for o in list(opts) + [""]:
            s = join(head, o)
            if len(s) <= self.max_chars:
                return s
        room = self.max_chars - len(join("", "")) - 1
        s = join(cut(head, max(room, 20)), "")
        return cut(s, self.max_chars)
