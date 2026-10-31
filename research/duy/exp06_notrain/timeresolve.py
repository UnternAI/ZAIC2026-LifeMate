from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Optional
from zoneinfo import ZoneInfo


DM = re.compile(r"(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?")

PUNCT = SENT_END | {",", ":"}

ISO_DT = re.compile(r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(:\d{2}(?:\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$")
ISO_D = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
HHMM = re.compile(r"^(\d{1,2}):(\d{2})(:\d{2})?$")


def _nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s or "")


@dataclass
class Shape:
    kind: str
    seconds: bool = True
    offset: bool = True
    hour2: bool = True


def shape_of_value(v) -> Optional[Shape]:

    if not isinstance(v, str):
        return None
    v = v.strip()
    m = ISO_DT.match(v)
    if m:
        return Shape("datetime", seconds=bool(m.group(6)), offset=bool(m.group(7)))
    if ISO_D.match(v):
        return Shape("date")
    m = HHMM.match(v)
    if m:
        return Shape("time", hour2=len(m.group(1)) == 2)
    return None


def temporal_params(tool) -> list[tuple[str, object]]:
    return [(k, s) for k, p in tool.props.items() if (s := param_shape(k, p)) is not None]


def tool_is_past(tool, param: str) -> bool:

    d = _nfc((getattr(tool, "spec", None) or {}).get("description") or "").strip().lower()
    if PAST_TOOL.search(d):
        return True
    pd = _nfc(((tool.props.get(param) or {}).get("description")) or "").lower()
    return bool(PAST_PARAM.search(pd))


def accepts(vals: list[str], v: str) -> bool:

    v = (v or "").strip()
    return any(v == x or (x.endswith("T*") and v.startswith(x[:-1])) for x in vals)


@dataclass
class Tok:
    w: str
    raw: str
    i: int


def tokenize(text: str) -> list[Tok]:
    text = _nfc(text)
    return [Tok(m.group(0).lower(), m.group(0), k) for k, m in enumerate(TOK.finditer(text))]


def _w(t: list[Tok], i: int) -> str:
    return t[i].w if 0 <= i < len(t) else ""


@dataclass
class Atom:
    kind: str
    a: int
    b: int
    val: object = None
    text: str = ""
    sub: str = ""
    wd: int = -1


@dataclass
class Frame:
    atoms: list = field(default_factory=list)
    tod: Optional[tuple] = None
    day: Optional[list] = None
    part: Optional[str] = None
    a: int = 0
    b: int = 0
    sent: int = 0
    clause: int = 0
    text: str = ""
    dayref: bool = False
    range_start: bool = False
    range_end: bool = False
    merged: bool = False


class Parser:


    def __init__(self, text: str, now: datetime, past: bool = False):
        self.text = _nfc(text or "")
        self.now, self.today, self.past = now, now.date(), past
        self.t = tokenize(self.text)
        self.atoms: list[Atom] = []
        self.flags: set[str] = set()
        self._scan()
        self.ranges = self._ranges()
        self.sent_of, self.clause_of = self._units()
        self.frames = self._frames()


    def w(self, i: int) -> str:
        return _w(self.t, i)

    def span(self, a: int, b: int) -> str:
        return " ".join(x.raw for x in self.t[a:b])

    def add(self, kind, a, b, val=None):
        self.atoms.append(Atom(kind, a, b, val, self.span(a, b)))

    def covered(self) -> set[int]:
        return {k for a in self.atoms for k in range(a.a, a.b)}


    def _corr(self, i):
        for pat in CORRECTION:
            if tuple(self.w(i + k) for k in range(len(pat))) == pat:
                self.add("corr", i, i + len(pat))
                return i + len(pat)
        return None


    def _date_dm(self, d: int, mth: Optional[int], yr: Optional[int] = None) -> Optional[date]:

        today = self.today
        try:
            if mth is None:
                try:
                    x = date(today.year, today.month, d)
                except ValueError:
                    x = None
                if self.past:
                    if x is None or x > today:
                        y, m2 = (today.year - 1, 12) if today.month == 1 else (today.year, today.month - 1)
                        x = date(y, m2, d)
                    return x
                if x is None or x < today:
                    y, m2 = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
                    x = date(y, m2, d)
                return x
            x = date(yr or today.year, mth, d)
            if yr is None and not self.past and x < today - timedelta(days=60):
                x = date(today.year + 1, mth, d)
            return x
        except ValueError:
            return None


    def _is_name(self, k: int) -> Optional[bool]:

        prev = self.w(k - 1)
        if prev in NAME_STRONG:
            return True
        if self.t[k].raw[:1].isupper():
            initial = k == 0 or prev in PUNCT
            nxt_cap = k + 1 < len(self.t) and self.t[k + 1].raw[:1].isupper()
            return not initial or nxt_cap
        if prev in NAME_BEFORE:
            return None
        return False


    def _apply_ranges(self, frames: list[Frame]):

        for m in self.ranges:
            A = max((f for f in frames if f.b <= m), key=lambda f: f.b, default=None)
            B = min((f for f in frames if f.a > m), key=lambda f: f.a, default=None)
            if A is None or B is None:
                self.flags.add("range_unclear")
                continue
            A.range_start, B.range_end = True, True
            if A.tod and B.tod:
                if A.day is None and (B.day or B.dayref):
                    A.day, A.dayref = (list(B.day) if B.day else B.day), B.dayref
                if A.part is None and B.part is not None and not A.tod[2] and not B.tod[2]:
                    ha, hb = A.tod[0] % 12, B.tod[0] % 12
                    if ha <= hb:
                        A.part = B.part
                    elif B.part in ("chieu", "trua") and 6 <= A.tod[0] <= 11:
                        A.part = "sang"
                    else:
                        self.flags.add("range_unclear")
                if B.day is None and A.day:
                    B.day = A.day
            elif A.tod and not B.tod:
                if A.day is None:
                    self.flags.add("range_unclear")
            elif B.tod and not A.tod:
                self.flags.add("range_unclear")

    def _corrections(self, frames: list[Frame]) -> list[Frame]:

        drop = set()
        marks = [a for a in self.atoms if a.kind == "corr"]
        for k in range(len(frames) - 1):
            A, B = frames[k], frames[k + 1]
            if A.range_start or B.range_end:
                continue
            between = any(A.b <= m.a and m.b <= B.a for m in marks)
            gap = [g.w for g in self.t[A.b:B.a]]
            repl = bool(gap) and len(gap) <= 2 and gap[0] in REPLACE_WORDS
            move = repl and any(x.w in MOVE_VERBS for x in self.t[:B.a])
            b_day = bool(B.day) or B.dayref
            if A.tod and B.tod and (between or repl):
                drop.add(k)
                B.day, B.part, B.dayref = B.day or A.day, B.part or A.part, B.dayref or (A.dayref and not B.day)
            elif A.tod is None and B.tod is None and between:
                drop.add(k)
                B.day, B.part, B.dayref = B.day or A.day, B.part or A.part, B.dayref or (A.dayref and not B.day)
            elif A.tod is None and B.tod is None and move and (A.day or A.dayref) and b_day:
                drop.add(k)
                B.part = B.part or A.part
            elif A.tod and B.tod is None and b_day and (between or move):
                drop.add(k)
                B.tod, B.part = A.tod, B.part or A.part
            elif A.tod is None and (A.day or A.dayref) and B.tod and b_day and (between or move):
                drop.add(k)
            elif A.tod and B.tod is None and B.part and not b_day and (between or move):
                self.flags.add("replace_part")
        return [f for k, f in enumerate(frames) if k not in drop]

    @property
    def offsets(self) -> list[Atom]:
        return [a for a in self.atoms if a.kind == "offset"]

    def anchors(self, kind: Optional[str] = None) -> list[Atom]:
        return [a for a in self.atoms if a.kind == "anchor" and (kind is None or a.val == kind)]

    def rel(self) -> list[Atom]:
        return [a for a in self.atoms if a.kind == "rel"]


def hour_options(h: int, part: Optional[str], is24: bool) -> list[tuple[int, int]]:

    if is24 or h >= 13:
        return [(h % 24, 0)] if h <= 24 else []
    if h == 0:
        return [(0, 0)]
    if part is None:
        return [(h, 0), (h + 12, 0)] if h < 12 else [(12, 0)]
    if part == "sang":
        return [(h, 0)] if h <= 11 else []
    if part == "trua":
        return [(h, 0)] if h in (11, 12) else [(h + 12, 0)] if h <= 2 else []
    if part == "chieu":
        return [(12, 0)] if h == 12 else [(h + 12, 0)]
    if part == "toi":
        return [(h + 12, 0)] if 6 <= h <= 11 else []
    if part == "dem":
        return [(h + 12, 0)] if 9 <= h <= 11 else [(0, 1)] if h == 12 else [(h, 1)] if h <= 4 else []
    return []


@dataclass
class Cand:
    value: object
    why: str


def resolve_tz(context: dict, now: datetime):

    name = (context or {}).get("timezone")
    if isinstance(name, str) and name.strip():
        try:
            return ZoneInfo(name.strip())
        except Exception:
            m = re.fullmatch(r"(?:UTC|GMT)?\s*([+-])(\d{1,2})(?::?(\d{2}))?", name.strip(), re.I)
            if m:
                off = timedelta(hours=int(m.group(2)), minutes=int(m.group(3) or 0))
                return timezone(-off if m.group(1) == "-" else off)
    return now.tzinfo


class Resolver:


    def parsers(self, past: bool) -> tuple[Parser, list[Parser]]:
        if past not in self._parsers:
            self._parsers[past] = (Parser(self.text, self.now, past),
                                   [Parser(x, self.now, past) for x in self.hist_texts])
        return self._parsers[past]

    def mk(self, d: date, hh: int, mi: int, sh: int = 0) -> datetime:
        return datetime(d.year, d.month, d.day, hh, mi, tzinfo=self.tz) + timedelta(days=sh)


    def _dates_for(self, p: Parser, f: Frame) -> tuple[list[date], str, list[Frame]]:

        if f.dayref:
            return [], "ref", []
        if f.day:
            return f.day, "explicit", []
        dayonly = [g for g in p.frames if g.tod is None and g.day and not g.dayref and not g.range_end]
        src = [g for g in dayonly if g.sent == f.sent and g.clause == f.clause]
        if not src:
            other = [g for g in dayonly if g.sent == f.sent]
            hour_clauses = {(h.sent, h.clause) for h in p.frames if h.tod}
            free = [g for g in other if (g.sent, g.clause) not in hour_clauses]
            if other and len(free) == len(other):
                src = free
        if src:
            out = []
            for g in src:
                out += [d for d in g.day if d not in out]
            return out, "inherited", src
        other_days = [d for g in p.frames if g is not f and g.sent == f.sent and g.day and not g.dayref
                      and not g.range_end for d in g.day]
        if other_days:
            return list(dict.fromkeys(other_days)), "union", []
        if any(g.tod is None and g.day for g in p.frames):
            return [], "elsewhere", []
        return [], "none", []

    def _part_for(self, p: Parser, f: Frame, src: list[Frame]) -> tuple[Optional[str], list[Frame]]:
        if f.part:
            return f.part, []
        if f.day:
            return None, []
        cands = [g for g in src if g.part] or [
            g for g in p.frames if g.tod is None and not g.day and g.part and not g.range_end and g.sent == f.sent
            and g.clause == f.clause]
        if len({g.part for g in cands}) == 1 and len({tuple(g.day or ()) for g in cands}) == 1:
            return cands[0].part, cands
        return None, []

    def _default(self, opts, mi: int, part: Optional[str], past: bool) -> Optional[list[datetime]]:

        today = self.now.date()
        vals = sorted({self.mk(today, hh, mi, sh) for hh, sh in opts})
        if past:
            before = [v for v in vals if v <= self.now]
            return [before[-1]] if before else None
        fut = [v for v in vals if v > self.now]
        if fut:
            if part is None and len(opts) == 2 and len(fut) == 2:
                return fut
            return [fut[0]]
        if part is not None and len(opts) == 1:
            return [vals[0] + timedelta(days=1)]
        return None

    def datetimes(self, p: Parser, f: Frame, allow_default: bool, past: bool = False,
                  used: Optional[set] = None) -> Optional[list[datetime]]:

        h, mi, is24 = f.tod
        days, how, src = self._dates_for(p, f)
        part, psrc = self._part_for(p, f, src)
        opts = hour_options(h, part, is24)
        if not opts or how in ("ref", "elsewhere"):
            return None
        if used is not None:
            used.update(id(g) for g in src + psrc)
        past_f = past or p.past_marked(f)
        if how == "inherited" and not past_f and min(days) < self.now.date():
            return None
        out = sorted({self.mk(d, hh, mi, sh) for d in days for hh, sh in opts})
        if how in ("explicit", "inherited"):
            return out
        if not allow_default:
            return None
        dflt = self._default(opts, mi, part, past_f)
        if dflt is None:
            return None
        if how == "union":
            out = [v for v in out if past_f or v.date() >= self.now.date()]
            return sorted(set(out) | set(dflt))
        return dflt

    def candidates(self, kind: str, entity_update: bool, past: bool = False, n_temporal: int = 1
                   ) -> tuple[Optional[list[Cand]], list[date], str]:

        p, hist = self.parsers(past)
        if p.flags:
            return None, [], "flag:" + sorted(p.flags)[0]
        if p.offsets:
            return None, [], "offset:" + p.offsets[0].text
        if p.anchors("entity"):
            return None, [], "anchor:" + p.anchors("entity")[0].text
        if p.unparsed_day:
            return None, [], "unparsed_day"
        if p.ranges and n_temporal == 1:
            return None, [], "range_single_param"
        if not any(f.dayref for f in p.frames):
            res = self._from(p, kind, entity_update, allow_default=True, past=past)
            if res and res[0]:
                return res[0], res[1], "request"
        if p.anchors("ref") and hist:


            for hp in reversed(hist):
                if hp.offsets or hp.anchors("entity") or hp.flags:
                    return None, [], "history_anchor"
                hc = self._merge(p, hp, kind, past)
                if hc is None:
                    continue
                return (hc, [], "history") if len(hc) == 1 else (None, [], "history_ambiguous")
            return None, [], "history_none"
        return None, [], "none" if not any(f.dayref for f in p.frames) else "dayref"

    def _explicit_days(self, p: Parser) -> list[date]:
        out = []
        for g in p.frames:
            for d in (g.day or []) if not g.dayref and not g.range_end else []:
                if d not in out:
                    out.append(d)
        return out

    def _dirdep(self, p: Parser, f: Frame) -> bool:

        pp, _ = self.parsers(not p.past)
        g = next((g for g in pp.frames if (g.a, g.b) == (f.a, f.b) and g.tod == f.tod), None)
        return g is None or self._dates_for(pp, g)[0] != self._dates_for(p, f)[0]


    def _render_dt(self, kind: str, dts: list[datetime], why: str) -> list[Cand]:
        if kind == "datetime":
            return [Cand(v, why) for v in dts]
        if kind == "date":
            return [Cand(d, why) for d in dict.fromkeys(v.date() for v in dts)]
        return [Cand(hm, why) for hm in dict.fromkeys((v.hour, v.minute) for v in dts)]


def _frame_text(p: Parser, d: date) -> str:
    for g in p.frames:
        if g.day and d in g.day:
            return g.text
    return d.isoformat()


def _dedup(cands: list[Cand]) -> list[Cand]:
    seen, out = set(), []
    for c in cands:
        if c.value not in seen:
            seen.add(c.value)
            out.append(c)
    return out


def pending_user_texts(history: list[dict], user_text: Optional[Callable[[int, dict], str]] = None) -> list[str]:

    out = []
    for i, turn in enumerate(history or []):
        if not isinstance(turn, dict):
            continue
        if turn.get("role") == "assistant":
            if any(_has_time_value(c.get("arguments")) for c in turn.get("tool_calls") or [] if isinstance(c, dict)):
                out = []
        elif turn.get("role") == "user":
            txt = user_text(i, turn) if user_text is not None else (turn.get("audio_text") or turn.get("text"))
            if isinstance(txt, str) and txt.strip():
                out.append(txt)
    return out


def _has_time_value(x) -> bool:
    if isinstance(x, dict):
        return any(_has_time_value(v) for v in x.values())
    if isinstance(x, list):
        return any(_has_time_value(v) for v in x)
    return isinstance(x, str) and bool(ISO_DT.match(x.strip()) or HHMM.match(x.strip()))


def render(value, shape: Shape, tz) -> str:
    if shape.kind == "time":
        h, m = value
        return f"{h:02d}:{m:02d}" if shape.hour2 else f"{h}:{m:02d}"
    if shape.kind == "date":
        return (value.date() if isinstance(value, datetime) else value).isoformat()
    s = value.strftime("%Y-%m-%dT%H:%M:%S" if shape.seconds else "%Y-%m-%dT%H:%M")
    if shape.offset:
        off = value.strftime("%z") if value.tzinfo else ""
        s += off[:3] + ":" + off[3:] if off else ""
    return s


def describe(value) -> str:
    if isinstance(value, datetime):
        return f"{WEEKDAYS_VI[value.weekday()]} {value:%d/%m/%Y} {value:%H:%M}"
    if isinstance(value, date):
        return f"{WEEKDAYS_VI[value.weekday()]} {value:%d/%m/%Y}"
    return f"{value[0]:02d}:{value[1]:02d}"


class TimeChecker:


    def __init__(self, mode: str, context: dict, request_text: str, history: list[dict],
                 user_text: Optional[Callable[[int, dict], str]] = None):
        self.mode = mode if mode in ("verify", "override") else "verify"
        self.blocked: dict = {}
        self.log: list[dict] = []
        self.error: Optional[str] = None
        try:
            self.r: Optional[Resolver] = Resolver(context, request_text, history or [], user_text)
        except Exception as e:
            self.r, self.error = None, f"{type(e).__name__}: {e}"


    def check(self, tool, args: dict, turn: Optional[int] = None) -> Optional[tuple[str, dict, str]]:

        try:
            return self._check(tool, args, turn)
        except Exception as e:
            self.error = f"{type(e).__name__}: {e}"
            return None
