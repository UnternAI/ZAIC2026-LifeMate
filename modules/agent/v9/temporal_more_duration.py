from __future__ import annotations

import re
from datetime import datetime, timedelta
from fractions import Fraction

_REFUSE = "REFUSE"
_SEC = {"giây": 1, "phút": 60, "tiếng": 3600, "giờ": 3600, "ngày": 86400, "tuần": 604800}
_MON = {"tháng": 1, "quý": 3, "năm": 12}
_RANK = {"năm": 7, "quý": 6, "tháng": 5, "tuần": 4, "ngày": 3, "tiếng": 2, "giờ": 2, "phút": 1, "giây": 0}

_HALF = {"giây": None, "phút": (0, 30), "tiếng": (0, 1800), "giờ": (0, 1800), "ngày": (0, 43200), "tuần": (0, 302400),
         "tháng": None, "quý": None, "năm": (6, 0)}
_NUA = {"phút": (0, 30), "tiếng": (0, 1800), "giờ": (0, 1800), "năm": (6, 0)}
_UNITS = set(_SEC) | set(_MON)
_NUMTOK = re.compile(r"\d+(?:[.,]\d+)?")
_PERIOD = re.compile(r"\b(?:sáng|trưa|chiều|tối|đêm|khuya)\b")
_TIME_TXT = re.compile(r"\d{1,2}\s*(?:giờ|h|g|:)|\bt\d|\d{4}-\d{2}-\d{2}[t ]\d|rưỡi|nửa đêm|\btrưa\b|bây giờ|hiện tại|lúc này"
                       r"|giờ này|\d{1,2}:\d{2}")
_DATE_TXT = re.compile(r"\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}|\b(?:nay|mai|mốt|kia|qua|thứ|chủ nhật|ngày|mùng|mồng|tháng|tuần)\b")
_Q_SUFFIX = re.compile(r"\s+(?:là|vào|thì|rơi\s+vào)\s+(thứ\s+mấy|ngày\s+(?:nào|mấy|bao\s+nhiêu)|(?:lúc\s+)?mấy\s+giờ|"
                       r"(?:lúc|khi)\s+nào|bao\s+giờ)$")
_WD_NAME = ["thứ hai", "thứ ba", "thứ tư", "thứ năm", "thứ sáu", "thứ bảy", "chủ nhật"]
_NOW_TXT = re.compile(r"(?:bây giờ|hiện tại|lúc này|now)")
_NOW_TAIL = r"(?:nữa|(?:kể\s+|tính\s+)?từ\s+(?:bây\s+giờ|giờ|lúc\s+này|hiện\s+tại))"


class _Dur:
    def __init__(self, months: int, secs: Fraction):
        self.months, self.secs = months, secs


def _is_num(t: str) -> bool:
    return bool(_NUMTOK.fullmatch(t))


def _dur(text: str, clock_ok: bool = False):

    toks = text.replace(",", " , ").split() if not re.search(r"\d,\d", text) else text.split()
    n = len(toks)
    if n == 0:
        return None
    months, secs, refuse, i = 0, Fraction(0), False, 0
    last_rank, last_unit, last_had_part = 99, None, False

    def add(pair):
        nonlocal months, secs
        months += pair[0]
        secs += pair[1]

    while i < n:
        t = toks[i]
        if t in ("và", ",", "lẻ") and 0 < i < n - 1:
            i += 1
            continue
        if t == "nửa" and i + 1 < n and toks[i + 1] in _UNITS:
            u = toks[i + 1]
            if _RANK[u] >= last_rank:
                return None
            v = _NUA.get(u)
            if v is None:
                refuse = True
            else:
                add(v)
            last_rank, last_unit, last_had_part, i = _RANK[u], u, True, i + 2
            continue
        if i == 0 and t in _UNITS and n > 1 and toks[1] == "rưỡi":
            if t == "giờ" and not clock_ok:
                return None
            v = _HALF[t]
            if v is None:
                refuse = True
            else:
                add((_MON.get(t, 0), _SEC.get(t, 0)))
                add(v)
            last_rank, last_unit, last_had_part, i = _RANK[t], t, True, 2
            continue
        if _is_num(t) and i + 1 < n and toks[i + 1] == "đêm":
            return _REFUSE
        if _is_num(t) and i + 1 < n and toks[i + 1] in _UNITS:
            u = toks[i + 1]
            if _RANK[u] >= last_rank:
                return None
            val = Fraction(t.replace(",", "."))
            if u in _MON:
                if val.denominator != 1:
                    refuse = True
                else:
                    add((int(val) * _MON[u], 0))
            else:
                add((0, val * _SEC[u]))
            j, part = i + 2, False
            if j < n and toks[j] == "rưỡi":
                if u == "giờ" and not clock_ok:
                    return None
                v = _HALF[u]
                if v is None:
                    refuse = True
                else:
                    add(v)
                j, part = j + 1, True
            elif j + 1 < n and toks[j] == "kém" and u in ("tiếng", "giờ") and _is_num(toks[j + 1]) and int(toks[j + 1]) < 60:
                if u == "giờ" and not clock_ok:
                    return None
                add((0, -60 * int(toks[j + 1])))
                j += 2
                if j < n and toks[j] == "phút":
                    j += 1
                part = True
            elif u == "ngày" and j < n and toks[j] == "đêm":
                j += 1
            elif u == "ngày" and j + 1 < n and _is_num(toks[j]) and toks[j + 1] == "đêm":
                if toks[j] != t:
                    refuse = True
                j += 2
            last_rank, last_unit, last_had_part, i = _RANK[u], u, part, j
            continue
        if (_is_num(t) and i == n - 1 and last_unit in ("tiếng", "giờ", "phút") and not last_had_part
                and "." not in t and "," not in t and int(t) < 60):
            if last_unit == "giờ" and not clock_ok:
                return None
            add((0, int(t) * (60 if last_unit != "phút" else 1)))
            i += 1
            continue
        return None
    if last_unit is None:
        return None
    if refuse:
        return _REFUSE
    if secs.denominator != 1:
        return _REFUSE
    return _Dur(months, secs)


def _shift(dt: datetime, d: _Dur, sign: int) -> datetime:
    from modules.agent.v9.temporal_more import _add_months
    if d.months:
        dt = _add_months(dt, sign * d.months)
    return dt + sign * timedelta(seconds=int(d.secs))


def _prep(raw: str) -> str:
    from modules.agent.v9.temporal_ir import _NUMW, _words_to_digits
    e = raw.strip().replace("−", "-").replace("–", "-").rstrip("?.!").strip()
    e = re.sub(r"\s+", " ", e)

    numw = set(_NUMW) | {"mươi", "trăm", "linh", "lẻ"}
    toks = e.split(" ")
    for k in range(1, len(toks)):
        if toks[k] != "năm" or not (toks[k - 1] in numw or toks[k - 1] == "nửa" or toks[k - 1].isdigit()):
            continue
        rest = toks[k + 1:]
        j = 0
        while j < len(rest) and rest[j] in numw:
            j += 1
        if j == 0 or (j < len(rest) and rest[j] in ("tháng", "ngày", "tuần", "tiếng", "phút")):
            toks[k] = "NAMU"
    e = _words_to_digits(" ".join(toks)).replace("NAMU", "năm")
    e = re.sub(r"\b(giây|phút|tiếng|giờ)\s+đồng\s+hồ\b", r"\1", e)
    return re.sub(r"\s+", " ", e).strip()


def _fmt(dt: datetime, q: str | None) -> str:
    if q and q.startswith("thứ"):
        return f"{_WD_NAME[dt.weekday()]}, {dt.date().isoformat()}"
    return dt.isoformat()


def _exact(v: Fraction) -> str | None:
    from modules.agent.v9.temporal_ir import _fmt_exact
    d = v.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    return _fmt_exact(v) if d == 1 else None


def compute(raw: str, now: datetime, sub):
    from modules.agent.v9 import temporal_more as tm

    low = raw.strip().lower()

    if re.fullmatch(r"(?:sau|trong(?:\s+vòng)?)\s+\d{1,2}\s+giờ", low):
        return ("none", None)

    if re.search(r"\b(?:hoặc|hay)\b", low) or tm._LUNAR.search(low) or tm._DST_ZONE.search(low) or "⟦" in low:
        return None
    if not re.search(r"giây|phút|tiếng|giờ|ngày|tuần|tháng|năm|quý|đêm|rưỡi|nửa|bao lâu|bao nhiêu|mấy|lùi|hoãn|dời|"
                     r"cách|sớm|muộn|trễ|chậm|cộng|trừ|thêm|bớt", low):
        return None
    e = _prep(low)

    def anc(txt: str):
        t = txt.strip()
        if not t:
            return None
        if _NOW_TXT.fullmatch(t):
            return now
        return tm._parse_iso(sub(tm._normalize(t, now)))

    def need_time_ok(a_txt: str, d) -> bool:
        """Lệch dưới một ngày từ một mốc chỉ có ngày (không có giờ) thì không tính (giờ của mốc chưa biết)."""
        return not (d.secs % 86400 and not _TIME_TXT.search(tm._normalize(a_txt, now)))

    def offset(a_txt: str, d, sign: int, q=None):
        if d == _REFUSE:
            return "none", None
        a = anc(a_txt)
        if a is None or not need_time_ok(a_txt, d):
            return "none", None
        return "value", _fmt(_shift(a, d, sign), q)


    for m in re.finditer(r"(?:^|(?<=\s))(hơn|gần|ngót|chưa\s+(?:tới|đến)|ít\s+nhất|tối\s+thiểu|tối\s+đa|trên|dưới|vài|dăm|"
                         r"vài\s+ba|mươi|chục)\s+(?:\d+(?:[.,]\d+)?\s+)?(?:giây|phút|tiếng|ngày|tuần|tháng|năm|giờ(?=\s+nữa))\b",
                         e):
        prev = e[:m.start()].split()[-1:] or [""]
        if prev[0] not in ("sớm", "muộn", "trễ", "chậm", "nhanh", "lâu", "nhiều", "ít", "lớn", "nhỏ", "dài", "ngắn", "giờ",
                           "h", "bằng", "kém"):
            return "none", None


    U = r"(phút|giây|tiếng|giờ|ngày|tuần)"
    m = (re.fullmatch(rf"(?:còn\s+(?:bao\s+nhiêu|mấy)|bao\s+nhiêu)\s+{U}(?:\s+nữa)?\s+(?:(?:là|thì|mới)\s+)?(?:(?:đến|tới)\s+)?(.+)", e)
         or re.fullmatch(rf"(?:từ\s+(?:bây\s+giờ|giờ|nay|hiện\s+tại|lúc\s+này)\s+)?(?:đến|tới)\s+(.+?)\s+(?:còn\s+)?(?:bao\s+nhiêu|mấy)"
                         rf"\s+{U}(?:\s+nữa)?", e)
         or re.fullmatch(rf"(?:còn\s+)?bao\s+lâu(?:\s+nữa)?\s+(?:(?:là|thì|mới)\s+)?(?:(?:đến|tới)\s+)?(.+)", e))
    if m:
        if m.re.pattern.startswith("(?:còn\\s+)?bao"):
            unit, a_txt = "phút", m.group(1)
        elif m.re.pattern.startswith("(?:từ"):
            a_txt, unit = m.group(1), m.group(2)
        else:
            unit, a_txt = m.group(1), m.group(2)
        if re.match(r"(?:là|thì|mới)\s", a_txt) or not re.search(r"\d|nay|mai|mốt|kia|thứ|chủ nhật|đêm", a_txt):
            return "none", None
        t = anc(a_txt)
        if t is None or t < now:
            return "none", None
        secs = int((t - now).total_seconds())
        if unit == "giây":
            return "value", f"{secs} giây"
        if unit == "phút":
            return "value", f"{secs // 60} phút"
        if unit in ("tiếng", "giờ"):
            v = _exact(Fraction(secs // 60, 60))
            return ("value", f"{v} {unit}") if v is not None else ("none", None)
        days = (t.date() - now.date()).days
        if unit == "ngày":
            return "value", f"{days} ngày"
        return ("value", f"{days // 7} tuần") if days % 7 == 0 else ("none", None)

    m = re.fullmatch(r"(?:bây\s+giờ|hiện\s+tại|lúc\s+này)\s*(?:-|trừ)\s*(.+)", e)
    if m and _dur(m.group(1)) is None:
        a = anc(m.group(1))
        return ("value", f"{int((now - a).total_seconds() // 60)} phút") if a is not None else ("none", None)


    q = None
    mq = _Q_SUFFIX.search(e)
    if mq:
        q, e = mq.group(1), e[:mq.start()].strip()


    m = (re.fullmatch(rf"(?:(?:sau|trong\s+vòng|trong)\s+)?(.+?)\s+{_NOW_TAIL}", e) or re.fullmatch(r"sau\s+(.+)", e)
         or re.fullmatch(r"(?:bây\s+giờ|hiện\s+tại|lúc\s+này)\s+(?:cộng(?:\s+thêm)?|thêm|\+)\s+(.+)", e))
    if m:
        d = _dur(m.group(1), clock_ok=True)
        if d == _REFUSE:
            return "none", None
        if d is not None:
            return "value", _fmt(_shift(now, d, 1), q)

    m = (re.fullmatch(r"(?:cách\s+đây|trước\s+đây)\s+(.+?)(?:\s+(?:về\s+)?trước)?", e)
         or re.fullmatch(r"(.+?)\s+(?:về\s+trước|trước(?:\s+đây)?)", e)
         or re.fullmatch(r"(?:bây\s+giờ|hiện\s+tại|lúc\s+này)\s+(?:trừ(?:\s+đi)?|bớt(?:\s+đi)?)\s+(.+)", e))
    if m:
        d = _dur(m.group(1), clock_ok=True)
        if d == _REFUSE:
            return "none", None
        if d is not None:
            return "value", _fmt(_shift(now, d, -1), q)


    m = re.fullmatch(r"(?:dời|chuyển|đổi|lùi|hoãn|đẩy|lui|đưa|kéo)(?:\s+(?:lại|lên|lịch|giờ|hẹn|lịch\s+hẹn))*(?:\s+(.+?))?"
                     r"\s+(?:sang|qua|thành)\s+(.+)", e)
    if m:
        a_txt, b_txt = m.group(1), m.group(2)
        mb = re.fullmatch(r"(.+?)\s+(sau|trước|nữa)", b_txt)
        if mb and _dur(mb.group(1)) is not None:
            if not a_txt:
                return "none", None
            return offset(a_txt, _dur(mb.group(1)), -1 if mb.group(2) == "trước" else 1, q)
        rb = anc(b_txt)
        if rb is None:
            return "none", None
        nb = tm._normalize(b_txt, now)
        tB, dB = bool(_TIME_TXT.search(nb)), bool(_DATE_TXT.search(nb))
        if not a_txt:
            return "value", _fmt(rb, q)
        ra = anc(a_txt)
        if ra is None:
            return "none", None
        tA = bool(_TIME_TXT.search(tm._normalize(a_txt, now)))
        if tB and dB:
            return "value", _fmt(rb, q)
        if tB:
            if not _PERIOD.search(nb) and 1 <= rb.hour <= 11 and not re.search(r"\b\d{2}:\d{2}\b|\b(?:1[3-9]|2[0-3])\s*(?:giờ|h)", nb):
                return "none", None
            return "value", _fmt(ra.replace(hour=rb.hour, minute=rb.minute, second=rb.second), q)
        if dB:
            return "value", _fmt(rb.replace(hour=ra.hour, minute=ra.minute, second=ra.second) if tA else rb, q)
        return "none", None

    def split_tail(body: str):

        toks = body.split()
        best = None
        for k in range(1, len(toks)):
            a_t, d_t = toks[:k], toks[k:]
            dirw = None
            for dw in (("về", "sau"), ("về", "trước"), ("ra", "sau"), ("lại",), ("thêm",), ("lên",), ("sớm", "lên"),
                       ("lên", "sớm"), ("sớm", "hơn"), ("muộn", "hơn"), ("trễ", "hơn"), ("sớm",), ("muộn",), ("trễ",), ("lùi",),
                       ("lùi", "lại"), ("sau",), ("trước",)):
                if tuple(a_t[-len(dw):]) == dw and len(a_t) > len(dw):
                    dirw, a_t = " ".join(dw), a_t[:-len(dw)]
                    break
            if a_t[-1] in _UNITS or a_t[-1] in ("và", "nửa", "đêm"):
                continue
            d = _dur(" ".join(d_t))
            if d is not None:
                best = (" ".join(a_t), " ".join(d_t), d, dirw)
                break
        return best


    m = re.fullmatch(r"(lùi|lui|hoãn|dời|đẩy|chuyển|đưa|kéo)((?:\s+(?:lại|lên|lùi|sớm|lịch|thêm))*)\s+(.+)", e)
    if m:
        st = split_tail(m.group(3))
        if st:
            a_txt, d_txt, d, dirw = st
            words = (m.group(1) + " " + m.group(2) + " " + (dirw or "")).split()
            later = any(w in ("lùi", "lui", "hoãn", "sau", "muộn", "trễ") for w in words)
            earlier = any(w in ("lên", "sớm", "trước") for w in words)
            if later == earlier:
                return "none", None
            return offset(a_txt, d, 1 if later else -1, q)
    m = re.fullmatch(r"(lùi|lui|hoãn|dời|đẩy)(?:\s+(?:lại|lên|lùi|sớm|thêm))*\s+(.+)", e)
    if m and _dur(m.group(2)) is not None:
        return "none", None


    m = re.fullmatch(r"cách\s+(?!đây\b)(.+?)(?:\s+(về\s+trước|về\s+sau|trước|sau))?", e)
    if m:
        st = split_tail(m.group(1))
        if st and st[3] is None:
            if not m.group(2):
                return "none", None
            return offset(st[0], st[2], -1 if "trước" in m.group(2) else 1, q)


    REL = r"(trước|sau|sớm\s+hơn|muộn\s+hơn|trễ\s+hơn|chậm\s+hơn|về\s+trước|về\s+sau)"
    for mm in re.finditer(rf"\s{REL}\s+(?:so\s+với\s+(?:lúc\s+)?)?", e):
        d_txt, a_txt = e[:mm.start()], e[mm.end():]
        d_txt = re.sub(r"^(?:khoảng|tầm|chừng)\s+", "", d_txt)
        d = _dur(d_txt)
        if d is None:
            continue
        if not re.search(r"\d|nay|mai|mốt|qua|kia|thứ|chủ nhật|đêm|trưa", a_txt):
            return "none", None
        return offset(a_txt, d, -1 if re.match(r"trước|sớm|về trước", mm.group(1)) else 1, q)

    m = re.fullmatch(r"(sớm|muộn|trễ|chậm)(?:\s+hơn)?\s+(.+?)\s+so\s+với\s+(?:lúc\s+)?(.+)", e)
    if m and _dur(m.group(2)) is not None:
        return offset(m.group(3), _dur(m.group(2)), -1 if m.group(1) == "sớm" else 1, q)
    m = re.fullmatch(r"(trước|sau|sớm\s+hơn|muộn\s+hơn|trễ\s+hơn|chậm\s+hơn)\s+(?:so\s+với\s+)?(.+)", e)
    if m:
        st = split_tail(m.group(2))
        if st and st[3] is None:
            a_txt, d_txt, d, _ = st

            return offset(a_txt, d, -1 if m.group(1).startswith(("trước", "sớm")) else 1, q)
    m = re.fullmatch(r"(?:sớm|muộn|trễ|chậm)(?:\s+hơn)?\s+(.+)", e)
    if m and _dur(m.group(1)) is not None:
        return "none", None

    OPS = (r"(cộng\s+thêm|cộng|thêm|trừ\s+đi|trừ|bớt\s+đi|bớt|sớm\s+hơn|muộn\s+hơn|trễ\s+hơn|chậm\s+hơn|sớm|muộn|trễ|chậm|"
           r"lùi\s+lại|lùi|hoãn\s+lại|hoãn|\+|-)")
    for mm in re.finditer(rf"\s{OPS}\s", e):
        a_txt, d_txt = e[:mm.start()], e[mm.end():]
        d = _dur(d_txt, clock_ok=False)
        if d is None:
            continue
        op = mm.group(1)
        if op in ("+", "-") and sub(raw) is not None:
            return None
        if not re.search(r"\d|nay|mai|mốt|qua|kia|thứ|chủ nhật|đêm|trưa|bây giờ|hiện tại", a_txt):
            return "none", None
        neg = op == "-" or op.startswith(("trừ", "bớt", "sớm"))
        return offset(a_txt, d, -1 if neg else 1, q)

    m = re.fullmatch(r"(.+?)\s+(?:kể\s+từ|tính\s+từ|từ)\s+(?:lúc\s+|ngày\s+(?=\S*\D))?(.+)", e)
    if m and not re.search(r"\b(?:đến|tới)\b", m.group(2)):
        d = _dur(m.group(1))
        if d is not None:
            a_txt = m.group(2)
            if not re.search(r"\d|nay|mai|mốt|qua|kia|thứ|chủ nhật|đêm", a_txt):
                return "none", None
            return offset(a_txt, d, 1, q)


    m = re.fullmatch(r"(.+?)\s*(?:→|->|=>|đổi\s+ra|đổi\s+sang|ra|sang)\s*(giờ\s+(?:và\s+)?phút|tiếng\s+(?:và\s+)?phút|phút|giây|giờ|"
                     r"tiếng|ngày|tuần)", e)
    if m and q is None:
        inner, unit = m.group(1).strip(), m.group(2)
        if re.search(r"phút", unit) and unit != "phút":
            r = sub(inner) if re.search(r"\d{4}-\d{2}-\d{2}", inner) else None
            if r is not None and re.fullmatch(r"-?\d+ phút", r):
                return "value", r
            d = _dur(inner)
            if d == _REFUSE or (d is not None and (d.months or d.secs % 60)):
                return "none", None
            if d is not None:
                return "value", f"{int(d.secs) // 60} phút"
            return None
        if sub(raw) is not None:
            return None
        d = _dur(inner)
        if d is None:
            return None
        if d == _REFUSE or d.months:
            return "none", None
        if unit == "giây":
            return "value", f"{int(d.secs)} giây"
        per = {"phút": 60, "giờ": 3600, "tiếng": 3600, "ngày": 86400, "tuần": 604800}[unit]
        v = _exact(d.secs / per)
        return ("value", f"{v} {unit}") if v is not None else ("none", None)
    if q is None and not re.search(r"\bgiờ\b", e):
        d = _dur(e)
        if d == _REFUSE:
            return "none", None
        if d is not None and sub(raw) is None:
            if d.months:
                return "none", None
            return "value", (f"{int(d.secs) // 60} phút" if d.secs % 60 == 0 else f"{int(d.secs)} giây")
    return None


RULES = [
    ("T1", "từ chối", "thời lượng ước lượng: hơn / gần / ngót / trên / dưới / ít nhất / tối đa / vài / dăm / chục + thời lượng",
     "gần 2 tiếng sau 3 giờ chiều -> None (trước: 15:00)"),
    ("T2", "tính", "'còn bao nhiêu phút / giây / tiếng / ngày / tuần (nữa) đến <mốc>', 'đến <mốc> còn bao nhiêu …', "
     "'còn bao lâu nữa đến <mốc>' = mốc − bây giờ; ngày / tuần đếm theo lịch; mốc đã qua hoặc giờ lẻ vô hạn -> None",
     "còn bao nhiêu phút đến 3 giờ chiều -> 300 phút (trước: 15:00)"),
    ("T3", "tính", "'bây giờ − <mốc>' -> số phút (có thể âm)", "bây giờ - 3 giờ chiều -> -300 phút (trước: None)"),
    ("T4", "tính", "từ bây giờ: '[sau | trong vòng] D nữa', 'sau D', 'D kể từ bây giờ', 'bây giờ cộng D' với D ghép / rưỡi / "
     "nửa / giây / tháng / năm; đuôi 'là thứ mấy' -> 'thứ X, ngày'", "một tuần rưỡi nữa -> +10 ngày 12 giờ (trước: None)"),
    ("T5", "tính", "về trước từ bây giờ: 'D trước', 'cách đây D', 'D về trước', 'bây giờ trừ D' với D ghép",
     "1 tiếng 30 phút trước -> 08:30 (trước: None)"),
    ("T6", "tính", "'dời / chuyển / lùi <mốc A> sang <mốc B>': B đủ ngày giờ -> B; B chỉ có giờ -> ngày của A (giờ 1–11 không "
     "có buổi -> None); B chỉ có ngày -> giờ của A; 'sang D sau' = A + D", "dời 3 giờ chiều mai sang thứ sáu -> thứ sáu 15:00"),
    ("T7", "tính", "'lùi / hoãn / lui <mốc> D' = muộn hơn; 'dời / đẩy / đưa <mốc> lên (sớm) D' = sớm hơn; không nói hướng "
     "('dời <mốc> 2 ngày') hoặc không có mốc -> None", "hoãn 3 giờ chiều mai 2 tiếng -> mai 17:00 (trước: mai 15:00)"),
    ("T8", "tính", "'cách <mốc> D về trước / về sau'; 'cách <mốc> D' không có hướng -> None",
     "cách ngày 20/11 3 ngày -> None (trước: 20/11)"),
    ("T9", "tính", "'D trước / sau / sớm hơn / muộn hơn / trễ hơn (so với) <mốc>' với D ghép / rưỡi / nửa / giây (V5 mở rộng); "
     "lệch dưới một ngày từ mốc chỉ có ngày -> None; mốc không phải ngày giờ -> None",
     "một tiếng rưỡi sau 3 giờ chiều -> 16:30 (trước: 15:00)"),
    ("T10", "tính", "đảo trật tự: 'trước / sau / sớm hơn / muộn hơn <mốc> D', 'sớm / trễ D so với <mốc>'; "
     "'trước 8 giờ 30 phút' (giờ + phút = một giờ trong ngày) giữ đường cũ; 'trễ 10 phút' không có mốc -> None",
     "trước ngày 20/11 2 ngày -> 2026-11-18 (trước: 20/11)"),
    ("T11", "tính", "'<mốc> cộng / thêm / trừ / bớt / sớm hơn / muộn hơn / lùi / hoãn D'; với + / − chỉ khi đường cũ trả None "
     "(D có giây, tháng / năm trên mốc nói, tuần rưỡi, ngày đêm…)", "3 giờ chiều mai cộng 2 tiếng -> mai 17:00 (trước: 15:00)"),
    ("T12", "tính", "'D kể từ / tính từ <mốc>' = mốc + D", "3 ngày kể từ ngày 20/11 -> 2026-11-23 (trước: 20/11)"),
    ("T13", "tính", "thời lượng đứng riêng hoặc '→ phút / giây / giờ / ngày / tuần' mà đường cũ không đọc được: giây lẻ -> "
     "'<n> giây', đổi đơn vị chỉ khi ra số thập phân hữu hạn; '→ giờ phút' -> '<n> phút'; 'N tháng', 'nửa ngày / tuần / "
     "tháng', 'N tháng rưỡi', 'N ngày M đêm' (N≠M), 'N đêm' -> None", "1 phút 30 giây -> 90 giây (trước: None)"),
]
