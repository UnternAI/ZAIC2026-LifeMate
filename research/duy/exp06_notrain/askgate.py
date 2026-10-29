from __future__ import annotations

import re
import sys
import unicodedata
from typing import Any, Iterable, Optional

ASK = "sys.ask_missing_info"
EMPTY = (None, "", [], {})
DEFAULT_TRIGGERS = ("dup", "nosrc")


_WARNED: set = set()


def norm(s: Any) -> str:

    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFC", str(s).lower())))


def has_marks(s: Any) -> bool:

    return fold(s) != norm(s)


def has_phrase(hay: str, needle: str) -> bool:

    return bool(needle) and f" {needle} " in f" {hay} "


def ngrams(tokens: list[str], n: int) -> set[str]:
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def display_name(rec: dict) -> Optional[str]:
    for k in DISPLAY_KEYS:
        v = rec.get(k)
        if isinstance(v, str) and v.strip():
            return v
    for k, v in rec.items():
        if isinstance(k, str) and k.lower().endswith(("name", "title")) and isinstance(v, str) and v.strip():
            return v
    return None


def record_lists(result: Any, path: str = "") -> list[tuple[str, list[dict]]]:

    out = []
    if isinstance(result, dict):
        for k, v in result.items():
            if isinstance(v, list) and v and all(isinstance(x, dict) for x in v) and any("id" in x for x in v):
                out.append((k, v))
            else:
                out += record_lists(v, k)
    elif isinstance(result, list):
        for v in result:
            out += record_lists(v, path)
    return out


def leaf_scalars(result: Any, key: str = "") -> list[tuple[str, Any]]:

    out = []
    if isinstance(result, dict):
        for k, v in result.items():
            out += leaf_scalars(v, str(k))
    elif isinstance(result, list):
        for v in result:
            out += leaf_scalars(v, key)
    elif isinstance(result, (str, int, float)) and not isinstance(result, bool):
        out.append((key, result))
    return out


_ISO_DT = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
_ISO_D = re.compile(r"YYYY-MM-DD|\d{4}-\d{2}-\d{2}(?!T)")


_ISO_ANY = re.compile(r"^(?:\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}.*)?|\d{1,2}:\d{2}(?::\d{2})?)$")

_MAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_DATEISH = re.compile(r"^\d{4}-\d{2}-\d{2}|^\d{1,2}[/.-]\d{1,2}[/.-]\d{2,4}$")


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text.lower())


def _tokens(text: str) -> list[str]:
    return re.findall(r"\d+(?:[.,]\d+)*|\w+", _nfc(text))


def scalar_of_class(cls: str, v: Any) -> bool:

    if cls == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if not isinstance(v, str):
        return False
    v = v.strip()
    if cls == "datetime":
        return bool(_ISO_DT.match(v))
    if cls == "date":
        return bool(re.match(r"\d{4}-\d{2}-\d{2}", v))
    if cls == "time":
        return bool(_ISO_DT.match(v) or re.match(r"\d{1,2}:\d{2}(?::\d{2})?$", v))
    return False


def _key_words(k: str) -> set[str]:
    return {w for w in re.split(r"[^a-z0-9]+", str(k).lower()) if len(w) >= 3}


class AskGate:
    def __init__(self, mode: str, catalog: dict, history: list[dict], request_text: Optional[str] = None, *,
                 triggers: Optional[Iterable[str]] = None, require_text: bool = True, nosrc_pool: str = "last_q",
                 nosrc_results: str = "keyed", dis_unigram: bool = True, dis_temporal: bool = True,
                 dup_values: bool = True, dup_scope: str = "contact", omit_guard: bool = True,
                 ordinal_answer: bool = True, history_user_text: bool = False, keep_marks: bool = True):

        self.mode = mode
        self.by_real = {t.real: t for t in catalog.values()}
        self.triggers = set(DEFAULT_TRIGGERS if triggers is None else triggers)
        self.request_text_source = "arg" if request_text else None
        self.request_text = request_text or ""
        self.active = mode in ("sub", "note") and (bool(self.request_text) or not require_text)
        if mode in ("sub", "note") and not self.active:
            _warn_once("no request_text: gate inert (harness6 must pass request_text=request_text to AskGate)")
        self.marks = keep_marks and has_marks(self.request_text)
        self.req = self.key(self.request_text)
        self.req_fold = fold(self.request_text)
        self.dis_unigram = dis_unigram
        self.dis_temporal = dis_temporal
        self.dup_values = dup_values
        self.dup_scope = dup_scope
        self.omit_guard = omit_guard
        self.ordinal_answer = ordinal_answer
        self.nosrc_pool = nosrc_pool
        self.nosrc_results = nosrc_results
        self.lists: list[dict] = []
        self.texts: list[str] = []
        self.raw_texts: list[str] = []
        self.replies: list[str] = []
        self.ep_scalars: list[tuple[str, Any]] = []
        self.last: Optional[dict] = None
        for turn in history or []:
            if not isinstance(turn, dict):
                continue
            keys = ("text",) if turn.get("role") != "user" or not history_user_text else ("text", "audio_text",
                                                                                           "transcript")
            if turn.get("role") == "assistant" and isinstance(turn.get("text"), str) and turn["text"].strip():
                self.replies.append(turn["text"])
            for k in keys:
                if isinstance(turn.get(k), str) and turn[k].strip():
                    self.texts.append(fold(turn[k]))
                    self.raw_texts.append(turn[k])
            for c, r in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
                if isinstance(c, dict):
                    self._ingest(c.get("name", ""), c.get("arguments") or {}, r, hist=True)
        self.last_reply = self.replies[-1] if self.replies else ""


    def key(self, s: Any) -> str:

        return norm(s) if self.marks else fold(s)

    def _ingest(self, real: str, args: dict, result: Any, hist: bool) -> None:
        tool = self.by_real.get(real)
        if tool is not None and tool.kind != "read":
            return
        for key, recs in record_lists(result):
            self.lists.append({"tool": str(real), "args": args if isinstance(args, dict) else {}, "key": key,
                               "records": recs, "hist": hist})

    def observe(self, tool, args: dict, result: Any) -> None:

        if tool is not None:
            self._ingest(tool.real, args, result, hist=False)
            self.ep_scalars += leaf_scalars(result)

    def _find(self, value: Any) -> Optional[tuple[dict, dict]]:

        v = str(value)
        for e in reversed(self.lists):
            for rec in e["records"]:
                if str(rec.get("id")) == v:
                    return e, rec
        return None


    def _queries(self, entry: dict) -> list[str]:
        return [self.key(a) for a in entry["args"].values() if isinstance(a, str) and a.strip()]

    def anchored(self, entry: dict, name: str) -> bool:

        return any(q == name for q in self._queries(entry)) or has_phrase(self.req, name)

    def rule_said(self) -> bool:
        low = " ".join(_tokens(self.request_text))
        return any(has_phrase(low, w) for w in SELECT_RULE)

    def ordinal_said(self, name: str) -> bool:

        if not self.ordinal_answer or "?" not in self.last_reply or not has_phrase(self.key(self.last_reply), name):
            return False
        low = " ".join(_tokens(self.request_text))
        return any(has_phrase(low, w) for w in ORDINAL)

    def ambiguous(self, entry: dict, group: list[dict], name: str) -> bool:
        return (self.anchored(entry, name) and not self.rule_said() and not self.ordinal_said(name)
                and not self.distinguished(group, name))

    def _pool_raw(self, name: str) -> list[str]:
        fname = fold(name)
        return [self.request_text] + [t for t, f in zip(self.raw_texts, self.texts) if has_phrase(f, fname)]

    def _pool(self, name: str) -> list[str]:

        fname = fold(name)
        return [self.req_fold] + [t for t in self.texts if has_phrase(t, fname)]

    def distinguished(self, group: list[dict], name: str) -> bool:

        pool = self._pool(name)
        fname = fold(name)
        if self.dis_temporal and any(_TEMPORAL.search(_nfc(t)) for t in self._pool_raw(name)):
            for f in {k for r in group for k in r}:
                vals = [r.get(f) for r in group]
                if all(isinstance(v, str) and _ISO_ANY.match(v) for v in vals) and len(set(vals)) > 1:
                    return True
        fields = {k for r in group for k, v in r.items() if k != "id" and k not in DISPLAY_KEYS
                  and isinstance(v, (str, int, float)) and not isinstance(v, bool)}
        for f in sorted(fields, key=str):
            vals = [fold(r.get(f, "")) for r in group]
            for i, val in enumerate(vals):
                if not val or any(val == o for j, o in enumerate(vals) if j != i):
                    continue
                cands = {val}
                vt = val.split()
                if len(vt) >= 3:
                    others = set().union(*(ngrams(o.split(), 2) for j, o in enumerate(vals) if j != i))
                    cands |= ngrams(vt, 2) - others
                if self.dis_unigram and len(vt) >= 2:
                    others = set(" ".join(o for j, o in enumerate(vals) if j != i).split())
                    cands |= {t for t in vt if t not in others and t not in STOP and
                              (len(t) >= 4 if t.isdigit() else len(t) >= 3)}

                cands = {c for c in cands if not has_phrase(fname, c)}
                if any(has_phrase(t, c) for t in pool for c in cands):
                    return True
        return False

    def contact_like(self, group: list[dict], name: str) -> bool:

        for r in group:
            for k, v in r.items():
                if k == "id":
                    continue
                if contact_value(v):
                    return True
                if isinstance(v, list) and any(contact_value(x) or (isinstance(x, str) and self.key(x) == name)
                                               for x in v):
                    return True
        return False

    def dup_group(self, entry: dict, rec: dict) -> Optional[list[dict]]:
        name = self.key(display_name(rec) or "")
        if not name:
            return None
        group = [r for r in entry["records"] if self.key(display_name(r) or "") == name]
        if len(group) < 2:
            return None
        if self.dup_scope == "contact" and not self.contact_like(group, name):
            return None
        return group

    def _content(self, s: str) -> list[str]:
        return [t for t in s.split() if len(t) >= 2 and not t.isdigit()]

    def best_phrase(self, name: str, text: str) -> str:

        toks = name.split()
        for n in range(len(toks), 0, -1):
            for g in sorted(ngrams(toks, n)):
                if has_phrase(text, g):
                    return g
        return ""

    def ref_list(self, ref: str) -> Optional[dict]:

        app, _, coll = str(ref).partition(".")
        return next((e for e in reversed(self.lists) if e["tool"].split(".")[0] == app and e["key"] == coll), None)

    def omitted_xref(self, tool, args: dict) -> list[str]:

        out = [p for p in tool.xref if p in tool.required and args.get(p) in EMPTY]
        groups = tool.one_of if isinstance(tool.one_of, list) else []
        groups = [g for g in groups if isinstance(g, (list, tuple))]
        if groups and not any(all(args.get(k) not in EMPTY for k in g) for g in groups):
            out += [k for g in groups for k in g if k in tool.xref and k not in out]
        return out

    def names_other(self, entry: dict, name: str) -> bool:

        for r in entry["records"]:
            n = self.key(display_name(r) or "")
            if n and n != name and len(n) >= 2 and not has_phrase(name, n) and has_phrase(self.req, n):
                return True
        return False


    def _value_twins(self, tool, args: dict):

        for p in tool.props:
            if p in tool.xref:
                continue
            vals = args.get(p)
            for v in (vals if isinstance(vals, list) else [vals]):
                if not isinstance(v, str) or not v.strip():
                    continue
                for entry in reversed(self.lists):
                    owners = [r for r in entry["records"] if any(
                        k != "id" and k not in DISPLAY_KEYS and fv == v for k, fv in r.items())]
                    if len(owners) != 1:
                        continue
                    rec = owners[0]
                    group = self.dup_group(entry, rec)
                    if group and self.ambiguous(entry, group, self.key(display_name(rec) or "")):
                        ref = f"{entry['tool'].split('.')[0]}.{entry['key']}"
                        xr = [q for q in tool.xref if (tool.props.get(q) or {}).get("x-ref") == ref]
                        yield p, (xr[0] if xr else p), rec, group
                    break


    def missing_required(self, tool, args: dict) -> list[str]:
        return [k for k in tool.required if args.get(k) in EMPTY]

    def _nosrc_texts(self) -> list[str]:
        if self.nosrc_pool == "history":
            return [self.request_text] + self.replies
        if self.nosrc_pool == "last" and self.last_reply:
            return [self.request_text, self.last_reply]
        if self.nosrc_pool == "last_q" and "?" in self.last_reply:
            return [self.request_text, self.last_reply]
        return [self.request_text]

    def result_source(self, cls: str, param: str) -> bool:

        if self.nosrc_results == "none":
            return False
        words = _key_words(param)
        for k, v in self.ep_scalars:
            if scalar_of_class(cls, v) and (self.nosrc_results == "any" or words & _key_words(k)):
                return True
        return False

    def check_nosrc(self, tool, args: dict) -> list[str]:
        if "nosrc" not in self.triggers or not self.request_text:
            return []
        out = []
        for k in self.missing_required(tool, args):
            spec = tool.props.get(k) or {}
            cls = value_class(spec)
            if cls is None:
                return []
            if any(has_source(cls, t) for t in self._nosrc_texts()) or self.result_source(cls, k):
                return []
            out.append(k)
        return out


    def substitute(self, tool, args: dict, validate_error: Optional[str]) -> Optional[dict]:
        self.last = None
        if not self.active or self.mode != "sub" or tool is None or tool.kind != "write" or not isinstance(args, dict):
            return None
        params, diag = self.check_xref(tool, args)
        if not params and validate_error:
            params = self.check_nosrc(tool, args)
            diag = {"hits": {"nosrc": params}} if params else diag
        if not params:
            return None
        self.last = diag
        return {"tool_name": tool.real, "params": params}


    def _xref_params(self, app: str, key: str) -> list[str]:
        ref = f"{app}.{key}"
        return sorted({p for t in self.by_real.values() if t.kind == "write"
                       for p, s in t.props.items() if isinstance(s, dict) and s.get("x-ref") == ref})


def _model(name: str) -> str:
    try:
        from lifemate import model_name
        return model_name(name)
    except Exception:
        return name.replace(".", "__")
