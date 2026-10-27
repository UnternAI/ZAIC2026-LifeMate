from __future__ import annotations

import re
import unicodedata
from datetime import datetime
from typing import Any, Iterator, Optional

import gs_common
from lifemate import ASK, canon, model_name, real_name
from tau2.data_model.message import ToolCall

from gs_agent import TurnHook
from gs_gate import GateHook
from gs_registry import flags, hook


def fold(s: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(s)).lower()).strip()


def request_text(sample: dict) -> str:
    return fold(sample.get("request_text") or sample.get("audio_text") or "")


SEARCH_VERB = re.compile(r"^(search|find|lookup|query)")
START_NAME = re.compile(r"^(start|begin|from)")
END_NAME = re.compile(r"^(end|finish|until|to)$")
MULTI_CONSUMER = 3


def is_iso_param(p: dict) -> bool:
    return p.get("format") == "date-time" or "ISO-8601" in (p.get("description") or "")


def is_window_param(p: dict) -> bool:

    return (p.get("format") in ("date", "date-time", "time") or
            bool(re.search(r"YYYY-MM-DD|ISO-8601|HH:MM", p.get("description") or "")))


def param_class(tool, name: str, p: dict) -> str:

    if p.get("x-ref"):
        return "ref"
    if is_window_param(p):
        return "window"
    if p.get("type") == "string" and "enum" not in p:
        if SEARCH_VERB.search(tool.real.split(".")[-1]) or name in SELECTOR_NAMES:
            return "selector"
        return "free"
    return "attr"


class Catalog:


    @staticmethod
    def of(gate) -> "Catalog":
        c = gate.__dict__.get("_gates_cat")
        if c is None:
            c = gate.__dict__["_gates_cat"] = Catalog(gate)
        return c


def duration_pair(tool) -> Optional[tuple[str, str]]:

    iso = [k for k, p in tool.props.items() if is_iso_param(p)]
    s = [k for k in iso if START_NAME.search(k)]
    e = [k for k in iso if END_NAME.search(k)]
    return (s[0], e[0]) if s and e else None


def walk_dicts(x: Any) -> Iterator[dict]:
    if isinstance(x, dict):
        yield x
        for v in x.values():
            yield from walk_dicts(v)
    elif isinstance(x, list):
        for v in x:
            yield from walk_dicts(v)


def flat(d: dict) -> dict:

    out: dict = {}
    queue = [d]
    while queue:
        cur = queue.pop(0)
        for k, v in cur.items():
            if isinstance(v, dict):
                queue.append(v)
            elif not isinstance(v, list):
                out.setdefault(k, v)
    return out


def same_value(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    if isinstance(a, str) and isinstance(b, str):
        return re.sub(r"\s+", "", fold(a)) == re.sub(r"\s+", "", fold(b))
    return a == b


class Timeline:


    def __init__(self, gate, history: list):
        self.gate = gate
        self.evs: list[dict] = []
        for turn in history or []:
            for c, r in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
                self.add(c["name"], c.get("arguments") or {}, r, "history")

    @staticmethod
    def of(gate, sample: dict) -> "Timeline":
        t = gate.__dict__.get("_gates_tl")
        if t is None:
            t = gate.__dict__["_gates_tl"] = Timeline(gate, sample.get("history") or [])
        return t

    def kind(self, real: str) -> str:
        t = self.gate.catalog.get(model_name(real))
        return t.kind if t else ""

    def add(self, name: str, args: dict, result: Any, src: str = "episode") -> None:
        real = real_name(name)
        self.evs.append({"name": real, "args": args or {}, "result": result, "kind": self.kind(real),
                         "app": real.split(".")[0], "src": src, "i": len(self.evs)})

    def fresh_reads(self) -> list[dict]:

        last_write: dict[str, int] = {}
        for e in self.evs:
            if e["kind"] == "write":
                last_write[e["app"]] = e["i"]
        return [e for e in reversed(self.evs) if e["kind"] == "read" and e["i"] > last_write.get(e["app"], -1)]

    def find_record(self, value: Any) -> Optional[dict]:

        if value is None or isinstance(value, (list, dict, bool)):
            return None
        for e in self.fresh_reads():
            for d in walk_dicts(e["result"]):
                if "id" in d and not isinstance(d["id"], (dict, list)) and str(d["id"]) == str(value):
                    return d
        return None


class Gate(GateHook):

    flag = ""
    order = 50

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, f"gate_{cls.flag}", False))

    def __init__(self, args, sample):
        super().__init__(args, sample)
        self.text = request_text(sample)

    def tl(self, gate) -> Timeline:
        return Timeline.of(gate, self.sample)

    @staticmethod
    def tool(gate, call):
        return gate.catalog.get(call.name)


@hook
class Recorder(GateHook):

    name, order = "gates_rec", 1

    @classmethod
    def enabled(cls, args) -> bool:
        return any(getattr(args, f"gate_{f}", False) for f in GATE_FLAGS)

    def annotate(self, gate, call, resp, content):
        Timeline.of(gate, self.sample).add(call.name, call.arguments or {}, resp)
        return content


@hook
class AskShape(Gate):

    name, flag, order = "gate_ask_shape", "ask_shape", 12

    def rewrite(self, gate, call):
        if real_name(call.name) != ASK or not isinstance(call.arguments, dict):
            return None
        a = call.arguments
        tn, params = a.get("tool_name"), a.get("params")
        if not isinstance(tn, str) or not isinstance(params, list):
            return None
        tgt = gate.catalog.get(model_name(real_name(tn)))
        if tgt is None or tgt.real == ASK:
            return None
        one_of = [p for grp in (tgt.one_of or []) for p in (grp if isinstance(grp, list) else [grp])]
        ps = [p for p in dict.fromkeys(x for x in params if isinstance(x, str))]
        known = [p for p in ps if p in tgt.props]
        ps = known or ps
        real_needed = [p for p in ps if p in tgt.required or p in one_of]
        if real_needed and len(real_needed) < len(ps):
            ps = real_needed
        xref = [p for p in one_of if tgt.props.get(p, {}).get("x-ref")]
        if xref:
            ps = list(dict.fromkeys(xref[0] if (p in one_of and not tgt.props[p].get("x-ref")) else p for p in ps))
        new = {**a, "tool_name": tgt.real, "params": ps}
        return call.model_copy(update={"arguments": new}) if new != a else None


@hook
class NoopWrite(Gate):

    name, flag, order = "gate_noop_write", "noop_write", 60


@hook
class HistDupWrite(Gate):

    name, flag, order = "gate_hist_dup_write", "hist_dup_write", 61

    def check(self, gate, call):
        t = self.tool(gate, call)
        if t is None or t.kind != "write" or REPEAT_CUE.search(self.text):
            return None
        key = (t.real, canon(call.arguments or {}))
        for e in self.tl(gate).evs:
            if e["src"] == "history" and e["kind"] == "write" and (e["name"], canon(e["args"])) == key:
                return "hist_dup_write: already done earlier in this conversation"
        return None


@hook
class ListUnfiltered(Gate):

    name, flag, order = "gate_list_unfiltered", "list_unfiltered", 20
    classes = ("attr",)

    def droppable(self, gate, t, name, p) -> bool:
        return param_class(t, name, p) in self.classes

    def rewrite(self, gate, call):
        t = self.tool(gate, call)
        args = call.arguments
        if t is None or t.kind != "read" or t.required or not isinstance(args, dict) or not args:
            return None
        if INFO_CUE.search(self.text) or RETRACT_CUE.search(self.text):
            return None
        cat = Catalog.of(gate)
        if t.real not in cat.sources or len(cat.consumers.get(t.real, ())) >= MULTI_CONSUMER:
            return None
        drop = [k for k in args if k in t.props and self.droppable(gate, t, k, t.props[k])]
        if not drop:
            return None
        return call.model_copy(update={"arguments": {k: v for k, v in args.items() if k not in drop}})


@hook
class ContactQuery(Gate):

    name, flag, order = "gate_contact_query", "contact_query", 22


def _iso(v: Any) -> Optional[datetime]:
    try:
        d = datetime.fromisoformat(v)
    except (TypeError, ValueError):
        return None
    return d if d.tzinfo else None


@hook
class PairComplete(Gate):

    name, flag, order = "gate_pair_complete", "pair_complete", 23

    def rewrite(self, gate, call):
        t = self.tool(gate, call)
        args = call.arguments
        if t is None or t.kind != "write" or not isinstance(args, dict):
            return None
        pair = duration_pair(t)
        refs = [k for k in t.xref if k in args]
        if not pair or len(refs) != 1:
            return None
        s, e = pair
        if (s in args) == (e in args):
            return None
        rec = self.tl(gate).find_record(args[refs[0]])
        if rec is None:
            return None
        cur = flat(rec)
        old_s, old_e, new = _iso(cur.get(s)), _iso(cur.get(e)), _iso(args.get(s) or args.get(e))
        if not (old_s and old_e and new) or old_e < old_s:
            return None
        delta = old_e - old_s
        fill = {e: (new + delta)} if s in args else {s: (new - delta)}
        k, v = next(iter(fill.items()))
        return call.model_copy(update={"arguments": {**args, k: v.isoformat(timespec="seconds")}})


TOKEN = re.compile(r"\w{3,}")


def tokens(x: Any) -> set:
    return set(TOKEN.findall(fold(x)))


def context_text(sample: dict) -> str:

    return " ".join(fold(t.get("audio_text") or t.get("text") or "") for t in sample.get("history") or [])


def tie_set(tl: Timeline, value: Any) -> tuple[Optional[dict], list]:

    if value is None or isinstance(value, (list, dict, bool)):
        return None, []
    for e in reversed(tl.evs):
        if e["kind"] != "read":
            continue
        recs = [d for d in walk_dicts(e["result"]) if "id" in d and not isinstance(d["id"], (dict, list))]
        mine = [d for d in recs if str(d["id"]) == str(value)]
        if not mine:
            continue
        f = flat(mine[0])
        key = next((k for k in NAME_KEYS if isinstance(f.get(k), str) and f[k].strip()), None)
        if key is None:
            return mine[0], [mine[0]]
        same = [d for d in recs if isinstance(flat(d).get(key), str) and fold(flat(d)[key]) == fold(f[key])]
        return mine[0], same
    return None, []


def tells_apart(rec: dict, tied: list, request: str, earlier: str = "") -> bool:

    f, req = flat(rec), tokens(request)
    others = [flat(d) for d in tied if d is not rec]
    for k, v in f.items():
        if k in ("id", *NAME_KEYS) or k.endswith("_id") or isinstance(v, bool):
            continue
        mine = tokens(v)
        for o in others:
            mine -= tokens(o.get(k, ""))
        if mine & req or (mine and len(fold(v)) >= 3 and fold(v) in earlier):
            return True
    return False


def collapse_dups(gate, tl: Timeline, calls: list[ToolCall], request: str, earlier: str = "") -> Optional[list[ToolCall]]:

    drop, ask = [], None
    for i, c in enumerate(calls):
        t = gate.catalog.get(c.name)
        if t is None or t.kind != "write" or not isinstance(c.arguments, dict):
            continue
        refs = [k for k in t.xref if k in c.arguments and not isinstance(c.arguments[k], (list, dict))]
        if len(refs) != 1:
            continue
        rec, tied = tie_set(tl, c.arguments[refs[0]])
        if rec is None or len(tied) < 2 or any(tells_apart(r, tied, request, earlier) for r in tied):
            continue
        drop.append(i)
        ask = ask or (t.real, refs[0])
    if not drop:
        return None
    kept = [c for i, c in enumerate(calls) if i not in drop]
    if not any(real_name(c.name) == ASK for c in kept):
        kept.append(ToolCall(id=f"gs_ask_{calls[0].id}", name=model_name(ASK),
                             arguments={"tool_name": ask[0], "params": [ask[1]]}))
    return kept


@hook
class DupAsk(TurnHook):

    name, order = "gate_dup_ask", 70

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, "gate_dup_ask", False))

    def __init__(self, args, sample):
        super().__init__(args, sample)
        self.request, self.earlier = request_text(sample), context_text(sample)
        self.skip = bool(PLURAL_CUE.search(self.request) or RETRACT_CUE.search(self.request))
        self.events: list[dict] = []


    def report(self) -> dict:
        return {"events": self.events}
