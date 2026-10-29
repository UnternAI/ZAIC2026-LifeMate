from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime, timedelta
from typing import Any, Iterator, Optional

import gs_common

from gates import Gate, fold, is_iso_param
from gs_registry import flags, hook


def _re(p: str) -> "re.Pattern":

    return re.compile(unicodedata.normalize("NFC", p))


_HHMM = _re(r"(\d{1,2}):(\d{2})")
_HMIN = _re(r"(\d{1,2})h(\d{1,2})?")


DM = _re(r"\b(\d{1,2})/(\d{1,2})\b")


NAME_MAI = re.compile(r"\bMai\b")

ISO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")


def mask_name(raw: str) -> str:

    if NAME_MAI.search(raw) and not MAI_DAYPART.search(unicodedata.normalize("NFC", raw).lower()):
        return NAME_MAI.sub(" ", raw)
    return raw


def weekdays(text: str) -> set:
    return {6 if m.group(2) else WD[m.group(1)] for m in WD_RE.finditer(text)}


def strings(x: Any) -> Iterator[str]:

    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for v in x.values():
            yield from strings(v)
    elif isinstance(x, list):
        for v in x:
            yield from strings(v)


def iso_dates(texts) -> set:

    out = set()
    for x in texts:
        for m in ISO_DATE.finditer(x):
            try:
                out.add(date(int(m.group(1)), int(m.group(2)), int(m.group(3))))
            except ValueError:
                pass
    return out


def resolve_date(req: str, all_t: str, now: datetime) -> Optional[date]:

    d0 = now.date()
    if OFFSET_W.search(OFFSET_OK.sub(" ", req)):
        return None
    wds = weekdays(req) or weekdays(all_t)
    dm = set()
    for m in DM.finditer(all_t):
        try:
            d = date(now.year, int(m.group(2)), int(m.group(1)))
        except ValueError:
            continue
        if not wds or d.weekday() in wds:
            dm.add(d)
    if len(dm) == 1:
        return next(iter(dm))
    if EXPLICIT_DATE.search(req):
        return None
    rel = []
    if REL0.search(req):
        rel.append(d0)
    if REL1.search(req):
        rel.append(d0 + timedelta(days=1))
    if REL2.search(NUM_MOT.sub(" ", req)):
        rel.append(d0 + timedelta(days=2))
    wdr = weekdays(req)
    if len(rel) == 1 and not wdr:
        return rel[0]
    if len(wdr) == 1 and not rel:
        wd = next(iter(wdr))
        monday = d0 - timedelta(days=d0.weekday())
        if NEXT_WEEK.search(req):
            return monday + timedelta(days=7 + wd)
        if THIS_WEEK.search(req):
            return monday + timedelta(days=wd)
        for k in range(1, 8):
            if (d0 + timedelta(days=k)).weekday() == wd:
                return d0 + timedelta(days=k)
    if ANAPH_W.search(req):
        return None
    if not rel and not wdr and not dm and not NOCUE_W.search(req):
        cand, _ = clock_candidates(req)
        if len(cand) == 1:
            h, mi = next(iter(cand))
            return d0 if (h, mi) > (now.hour, now.minute) else d0 + timedelta(days=1)
        if not cand:
            return d0
    return None


def _parse(v: Any) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(v)
    except (TypeError, ValueError):
        return None


@hook
class G2WriteDateFix(Gate):
    name, order = "g2_write_date_fix", 21

    @classmethod
    def enabled(cls, args) -> bool:
        return bool(getattr(args, "g2_write_date_fix", False))

    def __init__(self, args, sample):
        super().__init__(args, sample)
        raw = str(sample.get("request_text") or sample.get("audio_text") or "")
        self.req = fold(mask_name(raw))

        self.req_unmasked = fold(raw) if mask_name(raw) != raw else None
        self.now = _parse((sample.get("context") or {}).get("current_time"))
        self.ctx: list[str] = []
        for h in sample.get("history") or []:
            self.ctx.append(str(h.get("audio_text") or h.get("text") or ""))
            for r in h.get("tool_results") or []:
                self.ctx.extend(strings(r))

    def annotate(self, gate, call, resp, content):
        self.ctx.extend(strings(resp))
        return content

    def rewrite(self, gate, call):
        t = gate.catalog.get(call.name)
        args = call.arguments
        if t is None or t.kind != "write" or self.now is None or not isinstance(args, dict):
            return None
        keys = [k for k, v in args.items() if isinstance(v, str) and "T" in v and isinstance(t.props.get(k), dict)
                and is_iso_param(t.props[k]) and _parse(v) is not None]
        if not keys:
            return None
        d0 = self.now.date()
        D = resolve_date(self.req, fold(" \n ".join([self.req] + self.ctx)), self.now)
        if D is None:
            return None
        if self.req_unmasked is not None and D != resolve_date(
                self.req_unmasked, fold(" \n ".join([self.req_unmasked] + self.ctx)), self.now):
            return None
        seen = iso_dates(self.ctx)
        new = dict(args)
        for k in keys:
            v = args[k]
            p = _parse(v).date()
            if p == D or (p in seen and p != d0):
                continue
            nv = v.replace(p.isoformat(), D.isoformat(), 1)
            if nv != v and _parse(nv) is not None:
                new[k] = nv
        return call.model_copy(update={"arguments": new}) if new != args else None
