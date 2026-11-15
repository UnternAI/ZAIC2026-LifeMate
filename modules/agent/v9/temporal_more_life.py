from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta

_WD_IDX = {"hai": 0, "ba": 1, "tư": 2, "bốn": 2, "năm": 3, "sáu": 4, "bảy": 5}


def _w2d(s: str) -> str:
    from modules.agent.v9.temporal_ir import _words_to_digits

    s = re.sub(r"(?:(?<=của )|(?<=trong )|(?<=đầu )|(?<=cuối )|(?<=giữa )|(?<=hằng )|(?<=hàng )|(?<=mỗi )|(?<=mọi )|(?<=nửa )"
               r"|(?<=đầu tiên )|(?<=cuối cùng ))năm\b|\bnăm(?=\s+(?:nay|sau|tới|ngoái|trước|rồi|mới|\d{4})\b)", "NAMU", s)
    return _words_to_digits(s).replace("NAMU", "năm")


def _full(e: str, now: datetime):
    from modules.agent.v9.temporal_ir import resolve_ctx
    return resolve_ctx(e, now, ext=True, fix=True, ref_dates=[], more=True)


def _val(r):
    return ("value", r) if r is not None else ("none", None)


def _iso(d: date) -> str:
    return f"{d.year:04d}-{d.month:02d}-{d.day:02d}"


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip(" ,")


_HAS_CLOCK = re.compile(r"\b\d{1,2}\s*(?:giờ|h|g)\b|\b\d{1,2}:\d{2}\b|\brưỡi\b|\d{4}-\d{2}-\d{2}[t ]\d{1,2}:\d{2}")
_OPS = re.compile(r"[×*÷]")
_EXPLICIT_DAY = re.compile(r"\d{4}-\d{2}-\d{2}|\b\d{1,2}\s*/\s*\d{1,2}\b|\b(?:ngày|mùng|mồng|hôm)\s+\d{1,2}\b|\b\d{1,2}\s+tháng\b"
                           r"|\b(?:hôm\s+nay|nay|mai|mơi|mốt|ngày\s+kia|hôm\s+qua|qua|hôm\s+kia)\b"
                           r"|\bthứ\s+(?:hai|ba|tư|bốn|năm|sáu|bảy|[2-7])\b|\bchủ\s+nhật\b")


_RECUR = re.compile(r"\b(?:mỗi|hằng|hàng)\s+(?:ngày|sáng|trưa|chiều|tối|đêm|khuya|tuần|tháng|năm|quý|giờ|tiếng|buổi|thứ|chủ\s+nhật|"
                    r"sáng\s+sớm|\d+\s+(?:phút|tiếng|giờ|ngày|tuần|tháng))\b(?!\s+(?:nay|mai|mơi|mốt|qua|này|sau|tới|trước))"
                    r"|\bcách\s+(?:ngày|tuần|nhật|tháng)\b(?!\s+\d)|\bmọi\s+(?:ngày|tuần|tháng|sáng|trưa|chiều|tối)\b|\bđịnh\s+kỳ\b"
                    r"|\b(?:ngày|tuần|tháng|năm|sáng|trưa|chiều|tối|đêm|chủ\s+nhật|thứ\s+\S+)\s+nào\s+cũng\b"
                    r"|\bcác\s+(?:ngày|buổi|tối|sáng|chiều)\s+trong\s+tuần\b|\bthường\s+(?:xuyên|ngày)\b")


_VAGUE_DAY = re.compile(r"\b(?:hôm|bữa)\s+(?:bữa|hổm|nọ|tê|trước\s+nữa)\b|\bbữa\s+hổm\b|\bdạo\s+(?:này|trước|gần\s+đây|đó|nọ)\b"
                        r"|\bsắp\s+tới\b|\b(?:gần|mới)\s+đây\b|\bhồi\s+(?:trước|xưa|đó|nớ|ấy)\b|\bhôm\s+rồi\b"
                        r"|\b(?:hôm|bữa|ngày|tuần|tháng|lúc|khi)\s+nào\b|\bmột\s+(?:ngày|hôm|bữa)\s+(?:nào\s+)?đó\b"
                        r"|\b(?<!thứ )(?:vài|mấy|dăm|ít|một\s+vài|một\s+ít)\s+(?:hôm|bữa|ngày|tuần|bữa\s+nửa\s+tháng)(?:\s+nữa)?\b"
                        r"|\bkhi\s+(?:nào\s+)?rảnh\b|\bkhi\s+khác\b|\bhôm\s+khác\b|\bbữa\s+khác\b|\bmai\s+kia\b"
                        r"|\bbao\s+giờ\b(?!\s+(?:cũng))|\bsớm\s+nhất\s+có\s+thể\b|\bcàng\s+sớm\s+càng\s+tốt\b")

_VAGUE_SPAN = re.compile(r"(?<!ngày )\b(?:đầu|cuối|giữa)\s+năm\b|\bnửa\s+(?:đầu|cuối|sau)\s+năm\b|\b(?:đầu|cuối|giữa)\s+quý\b"
                         r"|\bquý\s+(?:\d|i{1,3}|iv|một|hai|ba|bốn|này|sau|tới|trước)\b"
                         r"|\bgiữa\s+(?:tuần|tháng)\b|\b(?:thượng|trung|hạ)\s+tuần\b"
                         r"|\btuần\s+(?:đầu|cuối|thứ\s+\S+)(?:\s+tiên|\s+cùng)?\s+(?:của\s+|trong\s+)?tháng\b"
                         r"|\bngày\s+đầu\s+năm\b")

_VAGUE_MOMENT = re.compile(r"\b(?:đầu|cuối)\s+giờ\s+(?:sáng|chiều|trưa|tối)\b|\b(?:đầu|cuối|giữa)\s+buổi(?:\s+(?:sáng|chiều|tối|trưa))?\b"
                           r"|(?<!\d )(?<!\d)\bgiờ\s+(?:hành\s+chính|cao\s+điểm|nghỉ\s+trưa|ăn\s+(?:sáng|trưa|tối|cơm)|ngủ|làm(?:\s+việc)?|tan\s+tầm)\b"
                           r"|\b(?:sau|trước)\s+(?:bữa|khi\s+ăn|giờ\s+ăn|khi\s+đi\s+làm|khi\s+về)\b|\btrước\s+khi\s+(?:đi\s+)?ngủ\b"
                           r"|\blúc\s+(?:đi\s+)?ngủ\b|\bkhi\s+(?:thức\s+dậy|ngủ\s+dậy|đi\s+ngủ|tan\s+làm|về\s+nhà)\b"
                           r"|\btan\s+(?:làm|tầm|học|ca|sở|trường)\b|\b(?:hết|sau)\s+giờ\s+làm\b|\b(?:đầu|cuối)\s+ca\b"
                           r"|\bca\s+(?:sáng|chiều|tối|đêm|ngày)\b|\bban\s+(?:ngày|đêm)\b|\bgiữa\s+trưa\b")

_PERSONAL = re.compile(r"\bsinh\s+nhật\b(?!\s+(?:của\s+)?(?:bác\s+hồ|chủ\s+tịch\s+hồ\s+chí\s+minh))|\b(?:đám\s+)?giỗ\b|\bđám\s+cưới\b"
                       r"|\bngày\s+cưới\b|\bkỷ\s+niệm\b|\bngày\s+(?:lĩnh\s+|nhận\s+|trả\s+|có\s+)?lương\b|\bhọp\s+lớp\b")

_SOLAR_TERM = re.compile(r"\b(?:tết\s+)?thanh\s+minh\b|\b(?:đông|hạ)\s+chí\b|\b(?:xuân|thu)\s+phân\b|\blập\s+(?:xuân|hạ|thu|đông)\b")

_WD_ROI = re.compile(r"\b(?:thứ\s+(?:hai|ba|tư|bốn|năm|sáu|bảy|[2-7])|chủ\s+nhật)\s+rồi\b")

_GIO_HON = re.compile(r"\b\d{1,2}\s*giờ\s+hơn\b(?!\s*\d)")

_PHU_NU = re.compile(r"\bngày\s+phụ\s+nữ\b(?!\s+việt\s+nam)")

_WORKDAY_ORD = re.compile(r"\bngày\s+làm\s+việc\s+thứ\b")


_FIXED = [
    (r"(?:ngày\s+)?white\s+day|valentine\s+trắng|(?:ngày\s+)?lễ\s+tình\s+nhân\s+trắng", 14, 3),
    (r"(?:ngày\s+)?cá\s+tháng\s+(?:tư|4)|ngày\s+nói\s+dối", 1, 4),
    (r"ngày\s+thành\s+lập\s+đảng(?:\s+cộng\s+sản)?(?:\s+việt\s+nam)?|ngày\s+đảng\s+cộng\s+sản(?:\s+việt\s+nam)?",
     3, 2),
    (r"ngày\s+thầy\s+thuốc(?:\s+việt\s+nam)?", 27, 2),
    (r"ngày\s+(?:quốc\s+tế\s+)?hạnh\s+phúc", 20, 3),
    (r"ngày\s+thành\s+lập\s+đoàn(?:\s+thanh\s+niên)?(?:\s+cộng\s+sản)?(?:\s+hồ\s+chí\s+minh)?|ngày\s+đoàn\s+thanh\s+niên(?:\s+cộng\s+sản)?(?:\s+hồ\s+chí\s+minh)?", 26, 3),
    (r"ngày\s+thể\s+thao\s+việt\s+nam", 27, 3),
    (r"ngày\s+sách(?:\s+và\s+văn\s+hóa\s+đọc)?(?:\s+việt\s+nam)?", 21, 4),
    (r"ngày\s+trái\s+đất", 22, 4),
    (r"(?:ngày\s+)?chiến\s+thắng\s+điện\s+biên(?:\s+phủ)?", 7, 5),
    (r"sinh\s+nhật\s+(?:của\s+)?(?:bác\s+hồ|chủ\s+tịch\s+hồ\s+chí\s+minh)|ngày\s+sinh\s+(?:của\s+)?(?:bác\s+hồ|chủ\s+tịch\s+hồ\s+chí\s+minh)",
     19, 5),
    (r"ngày\s+(?:quốc\s+tế\s+)?môi\s+trường(?:\s+thế\s+giới)?", 5, 6),
    (r"ngày\s+(?:báo\s+chí|nhà\s+báo)(?:\s+cách\s+mạng)?(?:\s+việt\s+nam)?", 21, 6),
    (r"ngày\s+gia\s+đình\s+việt\s+nam", 28, 6),
    (r"ngày\s+thương\s+binh(?:\s+liệt\s+sĩ|\s+liệt\s+sỹ)?", 27, 7),
    (r"(?:ngày\s+)?cách\s+mạng\s+tháng\s+(?:tám|8)(?:\s+thành\s+công)?|ngày\s+(?:truyền\s+thống\s+)?công\s+an\s+nhân\s+dân", 19, 8),
    (r"(?:ngày\s+)?giải\s+phóng\s+thủ\s+đô", 10, 10),
    (r"ngày\s+doanh\s+nhân(?:\s+việt\s+nam)?", 13, 10),
    (r"ngày\s+pháp\s+luật(?:\s+việt\s+nam)?", 9, 11),
    (r"(?:ngày|lễ)\s+độc\s+thân|singles?'?\s+day", 11, 11),
    (r"ngày\s+quốc\s+tế\s+(?:nam\s+giới|đàn\s+ông)", 19, 11),
    (r"ngày\s+(?:thành\s+lập\s+)?quân\s+đội\s+nhân\s+dân(?:\s+việt\s+nam)?|ngày\s+quốc\s+phòng\s+toàn\s+dân", 22, 12),
    (r"ngày\s+học\s+sinh\s*,?\s*sinh\s+viên(?:\s+việt\s+nam)?", 9, 1),
]
_FIXED_RE = [(re.compile(rf"\b(?:(?:vào|dịp|lễ)\s+)?(?:{p})\b"), d, m) for p, d, m in _FIXED]


_YEAR_TAIL = re.compile(r"\s*\bnăm\s+(nay|sau|tới|ngoái|trước|\d{4})\b")


def _nth_wd(y, mo, wd, n):
    first = date(y, mo, 1)
    return first + timedelta(days=(wd - first.weekday()) % 7 + 7 * (n - 1))


def _easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = b // 4, b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = c // 4, c % 4
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    mo = (h + l_ - 7 * m + 114) // 31
    return date(y, mo, (h + l_ - 7 * m + 114) % 31 + 1)


_THANKS = lambda y: _nth_wd(y, 11, 3, 4)
_COMPUTED = [
    (r"ngày\s+của\s+mẹ|ngày\s+hiền\s+mẫu|mother'?s\s+day", lambda y: _nth_wd(y, 5, 6, 2)),
    (r"ngày\s+của\s+(?:cha|bố|ba)|father'?s\s+day", lambda y: _nth_wd(y, 6, 6, 3)),
    (r"(?:lễ|ngày)\s+tạ\s+ơn\s+(?:ở\s+|của\s+)?canada", lambda y: _nth_wd(y, 10, 0, 2)),
    (r"(?:lễ|ngày)\s+tạ\s+ơn(?:\s+(?:ở\s+|của\s+)?mỹ)?|thanksgiving", _THANKS),
    (r"black\s+friday|thứ\s+sáu\s+đen", lambda y: _THANKS(y) + timedelta(days=1)),
    (r"cyber\s+monday", lambda y: _THANKS(y) + timedelta(days=4)),
    (r"thứ\s+(?:sáu|6)\s+tuần\s+thánh|thứ\s+sáu\s+tốt\s+lành|good\s+friday", lambda y: _easter(y) - timedelta(days=2)),
    (r"thứ\s+(?:năm|5)\s+tuần\s+thánh", lambda y: _easter(y) - timedelta(days=3)),
    (r"(?:chúa\s+nhật|chủ\s+nhật)\s+lễ\s+lá|lễ\s+lá", lambda y: _easter(y) - timedelta(days=7)),
    (r"(?:lễ|chủ\s+nhật|chúa\s+nhật)\s+phục\s+sinh|easter", _easter),
    (r"lễ\s+(?:chúa\s+)?thăng\s+thiên", lambda y: _easter(y) + timedelta(days=39)),
    (r"lễ\s+(?:chúa\s+thánh\s+thần\s+)?hiện\s+xuống|lễ\s+ngũ\s+tuần", lambda y: _easter(y) + timedelta(days=49)),
]
_COMPUTED_RE = [(re.compile(rf"\b(?:(?:vào|dịp)\s+)?(?:ngày\s+)?(?:{p})\b"), f) for p, f in _COMPUTED]


def _year_of(s, now):
    m = _YEAR_TAIL.search(s)
    if not m:
        return None, s
    v = m.group(1)
    y = int(v) if v.isdigit() else now.year + {"nay": 0, "sau": 1, "tới": 1, "ngoái": -1, "trước": -1}[v]
    return y, s[:m.start()] + " " + s[m.end():]


def _risky(d: date) -> bool:
    """Ngày có thể là nghỉ lễ Việt Nam (gồm nghỉ bù và lễ âm lịch): không đếm ngày làm việc qua những ngày này."""
    md = (d.month, d.day)
    return (md <= (1, 3) or (1, 14) <= md <= (2, 28) or (3, 30) <= md <= (5, 3) or (8, 30) <= md <= (9, 4))


def _is_work(d: date) -> bool:
    return d.weekday() < 5


def _step_work(start: date, n: int):

    d, k, step = start, 0, (1 if n > 0 else -1)
    while k < abs(n):
        d += timedelta(days=step)
        if _risky(d):
            return None
        if _is_work(d):
            k += 1
    return d


_NEXT_WORK = re.compile(r"\b(?:vào\s+)?ngày\s+làm\s+việc\s+(?:tiếp\s+theo|kế\s+tiếp|kế|tới|sau)\b")
_N_WORK = re.compile(r"\b(?:sau\s+|trong\s+(?:vòng\s+)?|cách\s+đây\s+)?(\d+)\s+ngày\s+làm\s+việc(?:\s+(nữa|tới|tiếp\s+theo|trước(?:\s+đây)?))?\b")
_EDGE_WORK = re.compile(r"\b(?:vào\s+)?ngày\s+làm\s+việc\s+(đầu\s+tiên|cuối\s+cùng|cuối)\s+(?:của\s+|trong\s+)?tháng"
                        r"(?:\s+(này|sau|tới|trước|\d{1,2}))?\b")


def _month_of(now, mod):
    y, mo = now.year, now.month
    if mod in ("sau", "tới"):
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    elif mod == "trước":
        y, mo = (y - 1, 12) if mo == 1 else (y, mo - 1)
    elif mod and mod.isdigit():
        mo = int(mod)
        if not 1 <= mo <= 12:
            return None
    return y, mo


def _edge_work(now, which, mod):
    ym = _month_of(now, mod)
    if ym is None:
        return None
    y, mo = ym
    first = "đầu" in which
    days = [date(y, mo, k) for k in range(1, calendar.monthrange(y, mo)[1] + 1)]
    if not first:
        days.reverse()
    for d in days:
        if _risky(d):
            return None
        if _is_work(d):
            if mod and mod.isdigit() and d < now.date():
                return _edge_work(now.replace(year=now.year + 1), which, mod)
            return d
    return None


_SOON = re.compile(r"\b(?:một\s+)?(?:lát|tí|chút|xíu|chốc|lúc|chốc\s+lát|lát\s+xíu|tẹo)\s+nữa\b")
_BARE_CLOCK = re.compile(r"(?:lúc\s+|vào\s+)?(\d{1,2})\s*(?:giờ|h|:)\s*(?:(\d{1,2})(?:\s*phút)?|(rưỡi))?")


def _soon(rest, now):
    rest = _clean(rest)
    if not rest:
        return ("none", None)
    m = _BARE_CLOCK.fullmatch(rest)
    if m:
        h, mi = int(m.group(1)), int(m.group(2) or 0) + (30 if m.group(3) else 0)
        if h > 23 or mi > 59:
            return ("none", None)
        hs = [h] if (h == 0 or h > 12) else [h % 12, h % 12 + 12]
        for hh in hs:
            t = now.replace(hour=hh, minute=mi, second=0, microsecond=0)
            if now < t <= now + timedelta(hours=12):
                return ("value", t.isoformat())
        return ("none", None)
    r = _full(rest, now)
    if r is None or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T.*", r) or datetime.fromisoformat(r) < now - timedelta(minutes=1):
        return ("none", None)
    return ("value", r)


def compute(raw: str, now: datetime, sub):
    s = _clean(_w2d(raw.replace("−", "-").replace("–", "-")))
    if _OPS.search(s):
        return None


    _wd = r"(?:thứ\s+(?:hai|ba|tư|bốn|năm|sáu|bảy|[2-7])|chủ\s+nhật)"
    chk = re.sub(rf"\b({_wd})\s+sắp\s+tới\b", r"\1", s)
    chk = re.sub(rf"\b({_wd})\s+tuần\s+(?:đầu|cuối|thứ\s+\S+)(?:\s+tiên|\s+cùng)?\s+(?:của\s+|trong\s+)?tháng\b", r"\1", chk)
    chk = re.sub(r"\bcòn\s+(?:mấy|bao\s+nhiêu)\b", "còn bao nhiêu", chk)


    if _RECUR.search(chk) and _HAS_CLOCK.search(chk):
        t = re.sub(r"\b(sáng|trưa|chiều|tối|đêm|khuya)\s+nào\s+cũng\b", r"\1", s)
        t = re.sub(r"\b(?:ngày\s+nào\s+cũng|(?:mỗi|hằng|hàng|mọi)\s+ngày|thường\s+ngày)\b", " ", t)
        if not _RECUR.search(t):
            return _val(_full(_clean(t), now))
    if _RECUR.search(chk) or _VAGUE_DAY.search(chk) or _VAGUE_SPAN.search(chk) or _SOLAR_TERM.search(chk) \
            or _WD_ROI.search(chk) or _GIO_HON.search(chk) or _PHU_NU.search(chk) or _WORKDAY_ORD.search(chk):
        if not re.search(r"\bngày\s+(?:đầu\s+tiên|cuối\s+cùng)\s+(?:của\s+|trong\s+)?năm\b", s):
            return ("none", None)
    if _VAGUE_MOMENT.search(s) and not _HAS_CLOCK.search(_VAGUE_MOMENT.sub(" ", s)):
        return ("none", None)
    if _PERSONAL.search(s) and not _EXPLICIT_DAY.search(s):
        return ("none", None)

    m = re.search(r"\b(?:vào\s+)?ngày\s+(đầu\s+tiên|cuối\s+cùng)\s+(?:của\s+|trong\s+)?năm(?:\s+(nay|sau|tới|ngoái|trước|\d{4}))?\b", s)
    if m:
        v = m.group(2)
        first = m.group(1).startswith("đầu")
        if v is None and first:
            return ("none", None)
        if v is None:
            y = now.year
        else:
            y = int(v) if v.isdigit() else now.year + {"nay": 0, "sau": 1, "tới": 1, "ngoái": -1, "trước": -1}[v]
        d = date(y, 1, 1) if first else date(y, 12, 31)
        return _val(_full(_clean(s[:m.start()] + " " + _iso(d) + " " + s[m.end():]), now))

    for rx, d, mo in _FIXED_RE:
        m = rx.search(s)
        if m:
            return _val(_full(_clean(s[:m.start()] + f" ngày {d} tháng {mo} " + s[m.end():]), now))

    for rx, f in _COMPUTED_RE:
        m = rx.search(s)
        if m:
            rest = s[:m.start()] + " " + s[m.end():]
            y, rest = _year_of(rest, now)
            d = f(y if y is not None else now.year)
            if y is None and d < now.date():
                d = f(now.year + 1)
            return _val(_full(_clean(_iso(d) + " " + rest), now))

    m = _NEXT_WORK.search(s)
    if m:
        d = _step_work(now.date(), 1)
        return ("none", None) if d is None else _val(_full(_clean(s[:m.start()] + " " + _iso(d) + " " + s[m.end():]), now))
    m = _EDGE_WORK.search(s)
    if m:
        d = _edge_work(now, m.group(1), m.group(2))
        return ("none", None) if d is None else _val(_full(_clean(s[:m.start()] + " " + _iso(d) + " " + s[m.end():]), now))
    m = _N_WORK.fullmatch(s)
    if m:
        lead = s.split()[0]
        back = (m.group(2) or "").startswith("trước") or lead == "cách"
        fwd = lead in ("sau", "trong") or m.group(2) in ("nữa", "tới", "tiếp theo")
        if back == fwd:
            return ("none", None)
        d = _step_work(now.date(), (-1 if back else 1) * int(m.group(1)))
        if d is None or int(m.group(1)) == 0:
            return ("none", None)
        return ("value", now.replace(year=d.year, month=d.month, day=d.day).isoformat())
    if re.search(r"\bngày\s+làm\s+việc\b", s):
        return ("none", None)

    m = _SOON.search(s)
    if m:
        return _soon(s[:m.start()] + " " + s[m.end():], now)

    if re.search(r"\bhồi\s+hôm\b", s):
        t = re.sub(r"\bhồi\s+hôm(?:\s+qua)?\b", "hôm qua" if re.search(r"\b(?:tối|đêm|khuya)\b", s) else "đêm qua", s)
        return _past(_full(_clean(t), now), now)
    m = re.search(r"\bhồi\s+(sáng|trưa|chiều|tối|đêm|khuya)\b(\s+(?:hôm\s+)?(?:qua|kia|nay))?", s)
    if m:
        if m.group(2):
            t = s[:m.start()] + m.group(1) + m.group(2) + s[m.end():]
        elif m.group(1) in ("tối", "đêm", "khuya"):
            if _HAS_CLOCK.search(s):
                return None
            return ("none", None)
        elif now.hour < {"sáng": 0, "trưa": 11, "chiều": 13}[m.group(1)]:
            return ("none", None)
        else:
            t = s[:m.start()] + m.group(1) + " nay" + s[m.end():]
        return _past(_full(_clean(t), now), now)

    if re.search(r"\b(?:tuần|tháng|năm)\s+rồi\b", s):
        t = re.sub(r"\btuần\s+rồi\b", "tuần trước", s)
        t = re.sub(r"\btháng\s+rồi\b", "tháng trước", t)
        t = re.sub(r"\bnăm\s+rồi\b", "năm ngoái", t)
        return _val(_full(t, now))

    m = re.search(r"\b(?:vào\s+)?(?:ngày|hôm|mùng|mồng)\s+(\d{1,2})\s+tháng\s+trước\b(?!\s+nữa)", s)
    if m:
        y, mo = (now.year - 1, 12) if now.month == 1 else (now.year, now.month - 1)
        dd = int(m.group(1))
        if not 1 <= dd <= calendar.monthrange(y, mo)[1]:
            return ("none", None)
        return _val(_full(_clean(s[:m.start()] + " " + _iso(date(y, mo, dd)) + " " + s[m.end():]), now))
    return None


def _past(r, now):
    if r is None or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T.*", r) or datetime.fromisoformat(r) > now:
        return ("none", None)
    return ("value", r)


RULES = [
    ("L1", "từ chối / tính", "lặp lại: mỗi / hằng / hàng tuần|tháng|năm, mỗi N tiếng, cách ngày, định kỳ -> None; lặp HẰNG NGÀY "
     "có giờ cụ thể ('8 giờ tối hằng ngày', 'tối nào cũng 7 giờ') = giờ đó hôm nay, như nhãn train",
     "thứ 2 hằng tuần -> None; tối nào cũng đúng 7 giờ -> 19:00 hôm nay (trước: 07:00)"),
    ("L2", "từ chối", "ngày không xác định: hôm bữa, bữa hổm, hôm nọ, bữa tê, dạo này, sắp tới, gần đây, hôm nào, vài hôm nữa, "
     "khi rảnh, bao giờ…", "hôm bữa 8 giờ -> None (trước: 08:00 hôm nay)"),
    ("L3", "từ chối", "phần mơ hồ của năm / quý / tháng / tuần: đầu|cuối|giữa năm, quý N, giữa tuần, thượng|trung|hạ tuần, "
     "tuần đầu|cuối tháng, ngày đầu|cuối năm", "cuối năm nay -> None (trước: hôm nay)"),
    ("L4", "từ chối", "mốc sinh hoạt không có giờ: đầu|cuối giờ chiều, giờ hành chính, giờ nghỉ trưa, sau bữa trưa, trước khi ngủ, "
     "tan làm, ca sáng, ban ngày…", "đầu giờ chiều mai -> None (trước: 00:00 mai)"),
    ("L5", "từ chối", "dịp riêng không kèm ngày: sinh nhật, giỗ, đám cưới, kỷ niệm, ngày lương, họp lớp",
     "sinh nhật mẹ 8 giờ -> None (trước: 08:00 hôm nay)"),
    ("L6", "từ chối", "tiết khí (thanh minh, đông chí, hạ chí, xuân / thu phân, lập xuân…): cần lịch thiên văn",
     "tết thanh minh -> None"),
    ("L7", "từ chối", "'thứ X rồi' không có 'tuần': tuần trước hay 'đã thứ X'", "thứ sáu rồi -> None (trước: thứ sáu tới)"),
    ("L8", "từ chối", "'N giờ hơn' không nói phút", "8 giờ hơn -> None (trước: 08:00)"),
    ("L9", "từ chối", "'ngày phụ nữ' không rõ 8/3 hay 20/10", "ngày phụ nữ -> None"),
    ("L10", "từ chối", "'ngày làm việc thứ N' (thứ tự hay thứ trong tuần?)", "ngày làm việc thứ 3 -> None (trước: thứ ba tới)"),
    ("L11", "viết lại", "ngày lễ dương lịch cố định mới: 9/1, 3/2, 27/2, 14/3 White Day, 20/3, 26/3, 27/3, 1/4, 21/4, 22/4, 7/5, "
     "19/5 sinh nhật Bác Hồ, 5/6, 21/6, 28/6, 27/7, 19/8, 10/10, 13/10, 9/11, 11/11, 19/11, 22/12",
     "ngày thầy thuốc việt nam 8 giờ sáng -> 2027-02-27T08:00"),
    ("L12", "tính", "ngày lễ tính theo năm: Ngày của Mẹ (CN thứ 2 tháng 5), Ngày của Cha (CN thứ 3 tháng 6), Tạ ơn Mỹ (thứ Năm "
     "thứ 4 tháng 11) / Canada, Black Friday, Cyber Monday, Phục sinh (computus) và các lễ theo Phục sinh",
     "ngày của mẹ năm sau -> 2027-05-09"),
    ("L13", "tính", "ngày làm việc (thứ Hai–Sáu): tiếp theo / kế tiếp, N ngày làm việc nữa / trước, đầu tiên / cuối cùng của "
     "tháng; đi qua ngày có thể nghỉ lễ VN -> None", "ngày làm việc tiếp theo (thứ Sáu) -> thứ Hai"),
    ("L14", "tính", "'lát / tí / chút / xíu / chốc nữa' + giờ: lần tới của giờ đó trong 12 tiếng; không giờ -> None",
     "tí nữa 3 giờ (10:00) -> 15:00 (trước: 03:00)"),
    ("L15", "tính", "'ngày đầu tiên / cuối cùng của năm [nay|sau|YYYY]' = 1/1 / 31/12", "ngày cuối cùng của năm -> 2026-12-31"),
    ("L16", "viết lại", "phương ngữ: 'hồi hôm' = tối / đêm qua; 'hồi sáng / trưa / chiều' = buổi đó hôm nay, phải đã qua; "
     "'hồi tối / đêm' không kèm ngày -> None", "hồi hôm 9 giờ -> 21:00 hôm qua (trước: 09:00 hôm nay)"),
    ("L17", "viết lại", "'tuần rồi / tháng rồi / năm rồi' (miền Nam) = tuần trước / tháng trước / năm ngoái",
     "thứ hai tuần rồi -> thứ Hai tuần trước (trước: thứ Hai tới)"),
    ("L18", "tính", "'ngày D tháng trước' = ngày D của tháng trước", "ngày 5 tháng trước -> 2026-10-05 (trước: 2026-12-05)"),
]
