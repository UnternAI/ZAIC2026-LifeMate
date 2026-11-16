from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta

_WDI = {"hai": 0, "ba": 1, "tư": 2, "bốn": 2, "năm": 3, "sáu": 4, "bảy": 5}
_WD = r"(?:thứ\s+(hai|ba|tư|bốn|năm|sáu|bảy)|(chủ\s+nhật))"
_NAM = r"(?:năm|5(?!\s*(?:\d|giờ|h|:|phút|tiếng|tháng|ngày|/)))"
_YW = {"nay": 0, "sau": 1, "tới": 1, "ngoái": -1, "trước": -1}


def _wd(m, g=1) -> int:
    return 6 if m.group(g + 1) else _WDI[m.group(g)]


def _iso(d: date) -> str:
    return f"{d.year:04d}-{d.month:02d}-{d.day:02d}"


def _mlen(y: int, mo: int) -> int:
    return calendar.monthrange(y, mo)[1]


def _shift_month(y: int, mo: int, k: int) -> tuple[int, int]:
    y2, m2 = divmod(mo - 1 + k, 12)
    return y + y2, m2 + 1


def _add_months(d: datetime, k: int) -> datetime:
    y, mo = _shift_month(d.year, d.month, k)
    return d.replace(year=y, month=mo, day=min(d.day, _mlen(y, mo)))


def _last_past(today: date, wd: int) -> date:
    return today - timedelta(days=(today.weekday() - wd - 1) % 7 + 1)


def _next_future(today: date, wd: int) -> date:
    return today + timedelta(days=(wd - today.weekday() - 1) % 7 + 1)


def _monday(today: date) -> date:
    return today - timedelta(days=today.weekday())


def _nth(y: int, mo: int, wd: int, n: int) -> date | None:
    """thứ wd lần thứ n trong tháng (n = -1: lần cuối)."""
    if n > 0:
        first = date(y, mo, 1)
        d = first + timedelta(days=(wd - first.weekday()) % 7 + 7 * (n - 1))
        return d if d.month == mo else None
    last = date(y, mo, _mlen(y, mo))
    return last - timedelta(days=(last.weekday() - wd) % 7)


def _in_week_n(y: int, mo: int, wd: int, n: int) -> date | None:
    """thứ wd của tuần lịch thứ n trong tháng (tuần thứ Hai..CN; tuần 1 chứa ngày 1; n = -1: tuần chứa ngày cuối)."""
    if n > 0:
        d = _monday(date(y, mo, 1)) + timedelta(days=7 * (n - 1) + wd)
    else:
        d = _monday(date(y, mo, _mlen(y, mo))) + timedelta(days=wd)
    return d if d.month == mo else None


_ORD = {"đầu tiên": 1, "thứ nhất": 1, "1": 1, "thứ hai": 2, "2": 2, "thứ ba": 3, "3": 3, "thứ tư": 4, "4": 4,
        "thứ năm": 5, "5": 5, "cuối cùng": -1, "cuối": -1}
_ORD_RE = r"(đầu\s+tiên|thứ\s+nhất|thứ\s+(?:hai|ba|tư|năm|[1-5])|cuối\s+cùng|cuối)"
_MON_MOD = r"(?:\s+(này|sau|tới|trước|\d{1,2})(?:\s+năm\s+(\d{4}|nay|sau|tới|ngoái|trước))?)?"


def _month_of(now: datetime, mod: str | None, ymod: str | None) -> tuple[int, int, bool] | None:
    """(năm, tháng, năm_rõ) của "tháng [này|sau|tới|trước|N] [năm …]"; None nếu tháng không hợp lệ."""
    y, mo = now.year, now.month
    if mod in ("sau", "tới"):
        y, mo = _shift_month(y, mo, 1)
    elif mod == "trước":
        y, mo = _shift_month(y, mo, -1)
    elif mod and mod.isdigit():
        if not 1 <= int(mod) <= 12:
            return None
        mo = int(mod)
        if ymod:
            y = int(ymod) if ymod.isdigit() else now.year + _YW[ymod]
            return y, mo, True
        return y, mo, False
    return y, mo, True


def _year_of(now: datetime, ymod: str | None) -> int:
    if not ymod:
        return now.year
    return int(ymod) if ymod.isdigit() else now.year + _YW[ymod]


def normalize(s: str, now: datetime) -> str:
    today = now.date()

    s = re.sub(r"\b((?:ngày|mùng|mồng)\s+\d{1,2})\s+tây\b", r"\1", s)
    s = re.sub(r"(?<!ngày )(?<!mùng )(?<!mồng )(?<![/\d])\b(\d{1,2})\s+tây\b", r"ngày \1", s)

    s = re.sub(r"\b(\d{1,2}\s+tháng\s+\d{1,2}|\d{1,2}/\d{1,2})\s+(?:năm|5)\s+(\d{2})\b(?![\d/:])",
               lambda m: f"{m.group(1)} năm 20{m.group(2)}" if "tháng" in m.group(1) else f"{m.group(1)}/20{m.group(2)}", s)
    s = re.sub(r"(?<![\d/.-])\b(\d{1,2})/(\d{1,2})/(\d{2})\b(?![\d/:])", r"\1/\2/20\3", s)

    s = re.sub(r"\b(tuần|tháng|năm)\s+(?:kế\s+tiếp|kế\s+tới|tiếp\s+theo|kế)\b", r"\1 sau", s)
    s = re.sub(r"\b(tuần|tháng)\s+rồi\b", r"\1 trước", s)

    s = re.sub(rf"(?:\bhôm\s+)?\b{_WD}\s+(?:vừa|mới)\s+(?:rồi|qua)\b",
               lambda m: _iso(_last_past(today, _wd(m))), s)


    def wk_past(m):
        wd = _wd(m)
        prev = _monday(today) - timedelta(days=7) + timedelta(days=wd)
        return _iso(prev) if prev == _last_past(today, wd) else m.group(0)
    s = re.sub(rf"(?:\bhôm\s+)?\b{_WD}\s+tuần\s+(?:vừa\s+qua|vừa\s+rồi|qua)\b", wk_past, s)

    s = re.sub(rf"\b{_WD}\s+sắp\s+tới\b", lambda m: _iso(_next_future(today, _wd(m))), s)

    def dmon(m):
        if m.group(2) in ("sau", "tới") and not m.group(3):
            return m.group(0)
        k = (-1 if m.group(2) == "trước" else 1) * (2 if m.group(3) else 1)
        y, mo = _shift_month(now.year, now.month, k)
        d = int(m.group(1))
        return _iso(date(y, mo, d)) if 1 <= d <= _mlen(y, mo) else m.group(0)
    s = re.sub(r"\b(?:ngày|hôm|mùng|mồng)\s+(?:(?:mùng|mồng)\s+)?(\d{1,2})\s+tháng\s+(trước|sau|tới)(\s+nữa)?\b", dmon, s)

    def same_day(m):
        unit, rel, twice = m.group(2), m.group(3), m.group(4)
        k = (-1 if rel in ("trước", "ngoái") else 1) * (2 if twice else 1)
        base = now if m.group(1) == "giờ này" else now.replace(hour=0, minute=0, second=0, microsecond=0)
        out = base + timedelta(days=7 * k) if unit == "tuần" else _add_months(base, k * (12 if unit == "năm" else 1))
        return out.strftime("%Y-%m-%dT%H:%M") if m.group(1) == "giờ này" else _iso(out.date())
    s = re.sub(r"\b(ngày\s+này|hôm\s+nay|giờ\s+này)\s+(tuần|tháng|năm)\s+(sau|tới|trước|ngoái)(\s+nữa)?\b",
               lambda m: same_day(m) if not (m.group(2) != "năm" and m.group(3) == "ngoái") else m.group(0), s)

    s = re.sub(rf"\bngày\s+cuối(?:\s+cùng)?\s+(?:của\s+|trong\s+)?{_NAM}(?:\s+(nay|sau|tới|ngoái|trước|\d{{4}}))?(?!\w)",
               lambda m: _iso(date(_year_of(now, m.group(1)), 12, 31)), s)
    s = re.sub(rf"\bngày\s+đầu(?:\s+tiên)?\s+(?:của\s+|trong\s+)?{_NAM}\s+(nay|sau|tới|ngoái|trước|\d{{4}})\b",
               lambda m: _iso(date(_year_of(now, m.group(1)), 1, 1)), s)

    def first_day(m):
        mm = _month_of(now, m.group(1), m.group(2))
        if mm is None:
            return m.group(0)
        y, mo, explicit = mm
        if not explicit and date(y, mo, _mlen(y, mo)) < today:
            y += 1
        return _iso(date(y, mo, 1))
    s = re.sub(rf"\bngày\s+đầu\s+tiên\s+(?:của\s+|trong\s+)?tháng{_MON_MOD}\b",
               lambda m: first_day(m) if m.group(1) else m.group(0), s)
    s = re.sub(r"\b(?:ngày\s+)?đầu\s+tháng\s+(\d{1,2})\s+năm\s+(\d{4}|nay|sau|tới|ngoái|trước)\b", first_day, s)

    def last_day_y(m):
        mm = _month_of(now, m.group(1), m.group(2))
        if mm is None:
            return m.group(0)
        y, mo, _ = mm
        return _iso(date(y, mo, _mlen(y, mo)))
    s = re.sub(r"\bngày\s+cuối(?:\s+cùng)?\s+(?:của\s+|trong\s+)?tháng\s+(\d{1,2})\s+năm\s+(\d{4}|nay|sau|tới|ngoái|trước)\b",
               last_day_y, s)

    def nth_y(m):
        mm = _month_of(now, m.group(4), m.group(5))
        if mm is None:
            return m.group(0)
        d = _nth(mm[0], mm[1], _wd(m), _ORD[re.sub(r"\s+", " ", m.group(3))])
        return _iso(d) if d else m.group(0)
    s = re.sub(rf"\b{_WD}\s+{_ORD_RE}\s+(?:của\s+|trong\s+)?tháng\s+(\d{{1,2}})\s+năm\s+(\d{{4}}|nay|sau|tới|ngoái|trước)\b",
               nth_y, s)


    def wk_of_month(m):
        mm = _month_of(now, m.group(4), m.group(5))
        if mm is None:
            return m.group(0)
        wd, n = _wd(m), _ORD[re.sub(r"\s+", " ", m.group(3))]

        def pick(y, mo):
            a, b = _nth(y, mo, wd, n), _in_week_n(y, mo, wd, n)
            return a if a is not None and a == b else None
        y, mo, explicit = mm
        d = pick(y, mo)
        if d is not None and not explicit and d < today:
            d = pick(y + 1, mo)
        return _iso(d) if d else m.group(0)
    s = re.sub(rf"\b{_WD}\s+(?:của\s+|trong\s+)?tuần\s+{_ORD_RE}\s+(?:của\s+|trong\s+)tháng{_MON_MOD}\b", wk_of_month, s)
    return re.sub(r"\s+", " ", s).strip()


_REFUSE = [

    re.compile(rf"\b{_WD}\s+tuần\s+(?:vừa\s+qua|vừa\s+rồi|qua)\b"),

    re.compile(rf"\btuần\s+{_ORD_RE}\s+(?:của\s+|trong\s+)tháng\b"),
    re.compile(r"\btuần\s+(?:thứ\s+)?(?:hai|ba|tư|năm|[1-5])\s+(?:của\s+|trong\s+)?tháng\b"),

    re.compile(r"(?<!ngày )(?<!hôm )(?<!mùng )(?<!mồng )(?<![\d/])\b\d{1,2}\s+tháng\s+(?:sau|tới)\b"),

    re.compile(rf"(?<!ngày )\b(?:đầu|giữa|cuối)\s+{_NAM}(?!\w)"),
    re.compile(rf"\bngày\s+đầu(?:\s+tiên)?\s+(?:của\s+|trong\s+)?{_NAM}(?!\w)"),
    re.compile(r"\bngày\s+đầu\s+tiên\s+(?:của\s+|trong\s+)?tháng\b(?!\s+(?:này|sau|tới|trước|\d))"),

    re.compile(r"\bngày\s+thứ\s+(?:hai|ba|tư|năm|sáu|bảy|nhất|\d{1,2})\s+(?:của|trong)\s+(?:tháng|tuần|năm)\b"),

    re.compile(r"\b(?:ngày|hôm|mùng|mồng)\s+(?:(?:mùng|mồng)\s+)?\d{1,2}\s+tháng\s+(?:trước|(?:sau|tới)\s+nữa)\b"),

    re.compile(rf"\b{_WD}\s+{_ORD_RE}\s+(?:của\s+|trong\s+)?tháng\s+\d{{1,2}}\s+năm\s+(?:\d{{4}}|nay|sau|tới|ngoái|trước)\b"),
]
_YEAR_RANGE = re.compile(r"(?:trong\s+)?năm\s+(?:nay|sau|tới|ngoái|trước|kia)(?:\s+nữa)?")


def _date_no_year(now: datetime, d: int, mo: int, y: int | None) -> date | None:
    try:
        cand = date(y or now.year, mo, d)
    except ValueError:
        return None if y else _try(now.year + 1, mo, d)
    if y is None and cand < now.date():
        return _try(now.year + 1, mo, d)
    return cand


def _try(y, mo, d):
    try:
        return date(y, mo, d)
    except ValueError:
        return None


def _weekday_conflict(s: str, now: datetime) -> bool:

    date_pat = (r"(?:(?:ngày|mùng|mồng)\s+)?(?:(?:mùng|mồng)\s+)?(\d{1,2})(?:\s*/\s*|\s+tháng\s+)(\d{1,2})"
                r"(?:(?:\s*/\s*|\s+năm\s+)(\d{4}))?\b(?!\s*(?:giờ|h\b|:))")
    iso_pat = r"(\d{4})-(\d{2})-(\d{2})"
    day_pat = r"(?:ngày|mùng|mồng)\s+(?:(?:mùng|mồng)\s+)?(\d{1,2})\b(?!\s*(?:/|tháng|giờ|h\b|:|\d))"
    sep = r"\s*,?\s*(?:\(\s*)?(?:là\s+|vào\s+)?"
    for pat, kind in ((rf"\b{_WD}{sep}{date_pat}", "f"), (rf"{date_pat}{sep}{_WD}\b", "r"),
                      (rf"\b{_WD}{sep}(?:ngày\s+)?{iso_pat}", "fi"), (rf"\b{_WD}{sep}{day_pat}", "fd")):
        for m in re.finditer(pat, s):
            if kind == "f":
                wd, d = _wd(m), _date_no_year(now, int(m.group(3)), int(m.group(4)), int(m.group(5)) if m.group(5) else None)
            elif kind == "r":
                wd, d = _wd(m, 4), _date_no_year(now, int(m.group(1)), int(m.group(2)), int(m.group(3)) if m.group(3) else None)
            elif kind == "fi":
                wd, d = _wd(m), _try(int(m.group(3)), int(m.group(4)), int(m.group(5)))
            else:
                dd = int(m.group(3))
                d = _try(now.year, now.month, dd)
                if d is None or d < now.date():
                    y, mo = _shift_month(now.year, now.month, 1)
                    d = _try(y, mo, dd)
                wd = _wd(m)
            if d is not None and d.weekday() != wd:
                return True
    return False


def compute(raw: str, now: datetime, sub):
    import modules.agent.v9.temporal_more as tm
    from modules.agent.v9.temporal_ir import _words_to_digits


    e = re.sub(r"\bnăm(?=\s+sau\s*$)", "NAMU", raw.strip())
    e = re.sub(r"\s+", " ", _words_to_digits(e)).replace("NAMU", "năm")
    m = re.fullmatch(r"(?:sau\s+(\d+)\s+(ngày|tuần)|(\d+)\s+(ngày|tuần|năm)\s+sau)(?:\s+nữa)?", e)
    if m:
        n, u = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        if u == "năm":
            return "value", _add_months(now, 12 * int(n)).isoformat()
        return "value", (now + timedelta(days=int(n) * (7 if u == "tuần" else 1))).isoformat()
    try:
        s = tm._normalize(raw, now)
    except Exception:
        return None
    if _YEAR_RANGE.fullmatch(s):
        return "none", None
    for rx in _REFUSE:
        if rx.search(s):
            return "none", None

    m = re.search(rf"\b{_WD}\s+này\b", s)

    if m and _wd(m) < now.weekday() and not re.search(r"\b(?:ngày|mùng|mồng)\s+\d{1,2}\b|\b\d{1,2}\s*/\s*\d{1,2}\b|\d{4}-\d{2}-\d{2}", s):
        return "none", None
    if _weekday_conflict(s, now):
        return "none", None

    m = re.fullmatch(r"(?:là\s+)?thứ\s+mấy\s+(?:của\s+|vào\s+)?(?:ngày\s+|hôm\s+)?(\d{4})-(\d{2})-(\d{2})"
                     r"|(?:ngày\s+|hôm\s+)?(\d{4})-(\d{2})-(\d{2})\s+(?:là|vào)\s+(?:ngày\s+)?thứ\s+mấy", s)
    if m:
        g = [int(x) for x in (m.group(1, 2, 3) if m.group(1) else m.group(4, 5, 6))]
        d = _try(*g)
        if d is None:
            return "none", None
        return "value", f"{['thứ hai', 'thứ ba', 'thứ tư', 'thứ năm', 'thứ sáu', 'thứ bảy', 'chủ nhật'][d.weekday()]}, {_iso(d)}"
    return None


RULES = [
    ("D1", "viết lại", "'D tây' / 'ngày D tây' = ngày D (dương lịch)", "20 tây -> ngày 20"),
    ("D2", "viết lại", "năm 2 chữ số sau ngày-tháng = 20YY: 'D tháng M năm YY', 'D/M năm YY', 'D/M/YY'",
     "20/11 năm 26 -> 2026-11-20"),
    ("D3", "viết lại", "'tuần / tháng / năm kế (tiếp) / tiếp theo' = '… sau'; 'tuần / tháng rồi' = '… trước'",
     "thứ hai tuần kế -> thứ hai tuần sau"),
    ("D4", "viết lại", "'(hôm) thứ X vừa rồi / vừa qua / mới rồi' = thứ X gần nhất đã qua (1..7 ngày trước)",
     "thứ sáu vừa qua (T4 18/11) -> 2026-11-13"),
    ("D5", "viết lại / từ chối", "'thứ X tuần qua / tuần vừa qua / tuần vừa rồi': thứ X tuần trước nếu trùng thứ X gần nhất "
     "đã qua, khác nhau -> None", "thứ hai tuần qua (T4) -> None; thứ năm tuần qua (T4) -> 2026-11-12"),
    ("D6", "viết lại", "'thứ X sắp tới' = thứ X gần nhất sau hôm nay (hôm nay là thứ X thì tuần sau)",
     "thứ tư sắp tới (T4 18/11) -> 2026-11-25"),
    ("D7", "viết lại / từ chối", "'ngày / mùng D tháng trước', '… tháng trước nữa / sau nữa / tới nữa'; ngày không có trong "
     "tháng đó -> None", "ngày 5 tháng trước -> 2026-10-05"),
    ("D8", "viết lại", "'ngày này / hôm nay / giờ này' + 'tuần / tháng / năm sau | tới | trước | ngoái' [nữa]: ±7 ngày, ±1 "
     "tháng / năm (kẹp cuối tháng); 'giờ này' giữ giờ hiện tại", "ngày này tháng sau (31/1) -> 28/2"),
    ("D9", "viết lại / từ chối", "'ngày cuối (cùng) (của) năm [năm]' = 31/12; 'ngày đầu (tiên) (của) năm <năm>' = 1/1; "
     "không nói năm nào cho 'ngày đầu năm' -> None", "ngày cuối cùng của năm -> 2026-12-31"),
    ("D10", "viết lại / từ chối", "'ngày đầu tiên của tháng …' = ngày 1; tháng có năm nói rõ: 'đầu / ngày cuối tháng M năm Y', "
     "'thứ X đầu tiên / thứ N / cuối của tháng M năm Y' (không có -> None)",
     "ngày cuối tháng 2 năm 2028 -> 2028-02-29"),
    ("D11", "viết lại / từ chối", "'thứ X tuần thứ N / tuần đầu tiên / tuần cuối của tháng …': chỉ khi 'thứ X lần N' và "
     "'thứ X của tuần lịch N' trùng nhau; 'tuần thứ N của tháng' không có thứ -> None",
     "thứ sáu tuần thứ hai của tháng sau -> 2026-12-11"),
    ("D12", "từ chối", "tên thứ mâu thuẫn với ngày nói kèm", "thứ ba ngày 20/11 (20/11 là thứ sáu) -> None"),
    ("D13", "tính", "'N ngày / tuần sau', 'sau N ngày / tuần', 'N năm sau' = bây giờ + N", "10 ngày sau -> 28/11 10:00"),
    ("D14", "từ chối", "khoảng năm: 'năm nay / sau / …' đứng một mình, 'đầu / giữa / cuối năm …'", "cuối năm nay -> None"),
    ("D15", "từ chối", "'thứ X này' (không chữ 'tuần') khi thứ X tuần này đã qua: tuần này hay tuần tới?",
     "thứ hai này (CN 22/11) -> None"),
    ("D16", "từ chối", "'N tháng sau / tới' không có 'ngày / mùng': ngày N tháng sau hay N tháng nữa?",
     "3 tháng sau -> None (trước: 2026-12-03)"),
    ("D17", "từ chối", "'ngày thứ hai / ba … của tháng / tuần / năm': ngày mùng 2 hay thứ Hai?",
     "ngày thứ hai của tháng sau -> None"),
    ("D18", "tính", "'thứ mấy' của một ngày mà các luật trên đã viết thành ISO", "thứ mấy ngày 5 tháng trước -> thứ hai, "
     "2026-10-05 (trước: thứ bảy, 2026-12-05)"),
]
