from __future__ import annotations

import calendar
import re
from datetime import date, datetime, timedelta, timezone
from fractions import Fraction

_PER = r"(?:sáng|trưa|chiều|tối|đêm|khuya)"
_WDW = ["hai", "ba", "tư", "năm", "sáu", "bảy"]
_WD_IDX = {"hai": 0, "ba": 1, "tư": 2, "bốn": 2, "năm": 3, "sáu": 4, "bảy": 5}
_WD_NAME = ["thứ hai", "thứ ba", "thứ tư", "thứ năm", "thứ sáu", "thứ bảy", "chủ nhật"]


_LUNAR = re.compile(r"\bâm\s+lịch\b|\b(?:ngày|mùng|mồng|tháng)\s+\d{1,2}\s+âm\b|\brằm\b|\btết\s+(?:nguyên\s+đán|âm|ta)\b"
                    r"|\btrung\s+thu\b|\bgiao\s+thừa\b(?!\s+dương)|\btháng\s+(?:giêng|chạp)\b|\bvu\s+lan\b|\bông\s+công\b"
                    r"|\bông\s+táo\b|\bmùng\s+\d\s+tết\b|\bhàn\s+thực\b|\bđoan\s+ngọ\b|\bgiỗ\s+tổ\b")

_DST_ZONE = re.compile(r"\bgiờ\s+(?:mỹ|anh|pháp|đức|ý|tây\s+ban\s+nha|úc|canada|châu\s+âu|new\s*york|london|paris|berlin|"
                       r"sydney|melbourne|los\s+angeles|california|toronto)\b")

_FIXED_ZONE = [(r"nhật(?:\s+bản)?|tokyo|hàn(?:\s+quốc)?|seoul", 9 * 60),
               (r"trung\s+quốc|bắc\s+kinh|thượng\s+hải|đài\s+loan|hồng\s+kông|hong\s*kong|singapore|malaysia|"
                r"philippines|phi-?líp-?pin|bali", 8 * 60),
               (r"thái(?:\s+lan)?|bangkok|lào|campuchia|indonesia|jakarta", 7 * 60),
               (r"myanmar|miến\s+điện", 6 * 60 + 30),
               (r"ấn\s+độ|india", 5 * 60 + 30),
               (r"utc|gmt", 0)]
_VN_ZONE = re.compile(r"\s*\b(?:theo\s+)?giờ\s+(?:vn|việt\s+nam|hà\s+nội|sài\s+gòn|tp\.?\s*hcm|hcm|hồ\s+chí\s+minh|ict|"
                      r"(?:gmt|utc)\s*\+\s*0?7(?::00)?)\b|\s*\(?\b(?:gmt|utc)\s*\+\s*0?7(?::00)?\)?")


_HOLIDAYS = [
    (r"đêm\s+(?:giáng\s+sinh|noel)|đêm\s+vọng|đêm\s+24\s+tháng\s+12", 24, 12),
    (r"giáng\s+sinh|noel|lễ\s+chúa\s+giáng\s+sinh", 25, 12),
    (r"tết\s+dương(?:\s+lịch)?|tết\s+tây|năm\s+mới\s+dương\s+lịch", 1, 1),
    (r"giao\s+thừa\s+dương(?:\s+lịch)?", 31, 12),
    (r"valentine|lễ\s+tình\s+nhân", 14, 2),
    (r"quốc\s+tế\s+phụ\s+nữ", 8, 3),
    (r"giải\s+phóng\s+miền\s+nam|thống\s+nhất\s+đất\s+nước", 30, 4),
    (r"quốc\s+tế\s+lao\s+động", 1, 5),
    (r"quốc\s+tế\s+thiếu\s+nhi", 1, 6),
    (r"quốc\s+khánh", 2, 9),
    (r"phụ\s+nữ\s+việt\s+nam", 20, 10),
    (r"halloween", 31, 10),
    (r"nhà\s+giáo(?:\s+việt\s+nam)?", 20, 11),
]
_HOLIDAY_RE = [(re.compile(rf"\b(?:(?:ngày|lễ|dịp)\s+)?(?:{p})\b"), d, m) for p, d, m in _HOLIDAYS]

_DUR_UNIT = r"(?:phút|tiếng|giờ|ngày|tuần|tháng|năm)"


def _iso_d(d: date) -> str:
    return f"{d.year:04d}-{d.month:02d}-{d.day:02d}"


def _add_months(d: datetime, months: int) -> datetime:

    y, m = divmod(d.month - 1 + months, 12)
    y, m = d.year + y, m + 1
    return d.replace(year=y, month=m, day=min(d.day, calendar.monthrange(y, m)[1]))


def _spoken_year(s: str) -> str:

    from .asr_post import _parse_sub1000

    digit = {"không": 0, "một": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}

    def thousands(m):
        rest = m.group(2).split()
        k = digit.get(m.group(1))
        if k is None:
            return m.group(0)
        if not rest:
            return f"năm {k * 1000}"
        if rest[0] in ("linh", "lẻ"):
            rest = ["không", "trăm"] + rest
        v = _parse_sub1000(rest)
        return f"năm {k * 1000 + v}" if v is not None else m.group(0)
    s = re.sub(r"\bnăm\s+(một|hai)\s+nghìn((?:\s+(?:không|một|hai|ba|bốn|tư|năm|lăm|sáu|bảy|tám|chín|mười|mươi|mốt|trăm|"
               r"linh|lẻ))*)", thousands, s)
    return re.sub(r"\bnăm\s+((?:(?:không|một|hai|ba|bốn|năm|sáu|bảy|tám|chín)\s+){3}(?:không|một|hai|ba|bốn|năm|sáu|bảy|tám|"
                  r"chín))\b", lambda m: "năm " + "".join(str(digit[w]) for w in m.group(1).split()), s)


def _normalize(s: str, now: datetime) -> str:
    """Luật viết lại N1–N14 trên chuỗi đã chữ thường; trả chuỗi mới (giống chuỗi vào khi không luật nào khớp)."""
    from .temporal_ir import _words_to_digits

    s = _spoken_year(s)

    s = re.sub(r"\bnăm(?=\s+(?:nữa|trước|trước\s+đây)\b)|(?<=\bsau )(\S+\s+)năm\b",
               lambda m: (m.group(1) or "") + "NAMU", s)
    s = re.sub(r"\b(giờ|h)\s+(?:linh|lẻ)\s+(?=\S)", r"\1 ", s)
    s = _words_to_digits(s).replace("NAMU", "năm")

    s = re.sub(r"\bnửa\s+đêm\b", "12 giờ đêm", s)

    s = _VN_ZONE.sub("", s)

    s = re.sub(r"\bthứ\s*([2-7])\b(?![:/h.,]\d)", lambda m: "thứ " + _WDW[int(m.group(1)) - 2], s)
    s = re.sub(r"\bt([2-7])\b(?![:/h.,]\d)", lambda m: "thứ " + _WDW[int(m.group(1)) - 2], s)
    s = re.sub(r"\b(?:cn|chủ\s+nhựt)\b", "chủ nhật", s)

    s = re.sub(r"\btuần\s+(này|sau|tới|trước)\s+(thứ\s+(?:hai|ba|tư|năm|sáu|bảy)|chủ\s+nhật)\b", r"\2 tuần \1", s)

    s = re.sub(r"\bbữa\s+(nay|qua|kia)\b", r"hôm \1", s)
    s = re.sub(r"\bbữa\s+mai\b", "mai", s)

    s = re.sub(r"(^|\b(?:ngày|bữa|hôm|sáng|trưa|chiều|tối|đêm|khuya|giờ)\s+)mơi\b", r"\1mai", s)
    s = re.sub(r"\b(?:bữa|hôm)\s+mai\b", "mai", s)

    def week2(m):
        wd = 6 if m.group(2) else _WD_IDX[m.group(1)]
        monday = now.date() - timedelta(days=now.weekday())
        return _iso_d(monday + timedelta(days=wd + (-14 if m.group(3) == "trước" else 14)))
    s = re.sub(r"\b(?:thứ\s+(hai|ba|tư|bốn|năm|sáu|bảy)|(chủ\s+nhật))\s+(?:tuần\s+)?(sau|tới|trước)\s+nữa\b", week2, s)

    for rx, d, mth in _HOLIDAY_RE:

        s = rx.sub(lambda m, d=d, mth=mth: ("đêm " if m.group(0).startswith("đêm") else "") + f"ngày {d} tháng {mth}", s)

    yr = {"nay": 0, "sau": 1, "tới": 1, "ngoái": -1, "trước": -1}
    s = re.sub(r"\b(\d{1,2})\s+tháng\s+(\d{1,2})\s+năm\s+(nay|sau|tới|ngoái|trước)\b",
               lambda m: f"{m.group(1)} tháng {m.group(2)} năm {now.year + yr[m.group(3)]}", s)
    s = re.sub(r"\b(\d{1,2})/(\d{1,2})\s+năm\s+(nay|sau|tới|ngoái|trước)\b",
               lambda m: f"{m.group(1)} tháng {m.group(2)} năm {now.year + yr[m.group(3)]}", s)

    s = re.sub(r"\b(\d{1,2})\s*(giờ|h)\s+(?:hơn|quá|linh|lẻ)\s+(\d{1,2})\b", r"\1 \2 \3", s)

    def ampm(m):
        h, mi, pm = int(m.group(1)), int(m.group(2) or 0), m.group(3).replace(".", "") == "pm"
        if not 1 <= h <= 12 or mi > 59:
            return m.group(0)
        h = (h % 12) + (12 if pm else 0)
        return f"{h:02d}:{mi:02d}"
    s = re.sub(r"(?<![\d:])\b(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)(?=\s|$|[,.;)])", ampm, s)


    s = re.sub(r"(?<![\d.:/-])\b(\d{1,2})[-.](\d{1,2})[-.](\d{4})\b(?![\d.:-])", r"\1/\2/\3", s)
    s = re.sub(r"(?<![\d.:/-])\b(\d{4})[/.](\d{1,2})[/.](\d{1,2})\b(?![\d./])",
               lambda m: f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}", s)
    s = re.sub(r"\b(ngày|mùng|mồng)\s+(\d{1,2})\.(\d{1,2})\b(?![\d.])", r"\1 \2/\3", s)
    s = re.sub(r"\s+(?:theo\s+)?(?:dương\s+lịch|lịch\s+dương)\b", "", s)

    s = re.sub(rf"\btừ\s+(\d{{1,2}})(\s+rưỡi)?\s+(đến|tới)\s+(\d{{1,2}})\s+giờ(\s+rưỡi)?(\s+{_PER})?\b",
               lambda m: f"từ {m.group(1)} giờ{m.group(2) or ''}{m.group(6) or ''} {m.group(3)} {m.group(4)} giờ"
                         f"{m.group(5) or ''}{m.group(6) or ''}", s)

    s = re.sub(r"\b(\d+)\s+(tiếng|giờ)\s+(\d{1,2})\s+nữa\b", r"\1 \2 \3 phút nữa", s)

    s = re.sub(r"\b([1-3])\s+khắc\b", lambda m: f"{15 * int(m.group(1))} phút", s)

    s = re.sub(r"\b(giờ|h)\s+thiếu\s+(\d)", r"\1 kém \2", s)

    s = re.sub(r"\b(\d{1,2})g(\d{2})\b", r"\1:\2", s)
    s = re.sub(rf"\b(\d{{1,2}})\s*g\b(?=\s+(?:{_PER}|nay|mai|mốt|hôm|ngày|thứ|chủ|lúc|$))", r"\1 giờ", s)
    s = re.sub(r"\b(\d{1,2})\s*g\s*$", r"\1 giờ", s)

    s = re.sub(r"\bbuổi\s+(sáng|trưa|chiều|tối|đêm)\b", r"\1", s)
    s = re.sub(r"\b(?:sáng\s+sớm|rạng\s+sáng|tảng\s+sáng|gần\s+sáng|sáng\s+tinh\s+mơ)\b", "sáng", s)
    s = re.sub(r"\b(?:xế\s+chiều|chiều\s+muộn)\b", "chiều", s)
    s = re.sub(r"\b(?:tối\s+muộn|chập\s+tối|nhá\s+nhem\s+tối)\b", "tối", s)
    s = re.sub(r"\b(?:đêm\s+muộn|nửa\s+khuya|đêm\s+khuya)\b", "khuya", s)

    s = re.sub(r"\b12\s*(?:giờ|h|:00)\s+tối\b", "12 giờ đêm", s)
    s = re.sub(r"\b24\s*(?:giờ|h|:00)(?!\s*\d)", "12 giờ đêm", s)

    s = re.sub(rf"(?<!ngày )(?<!hôm )(?<!mùng )(?<!mồng )(?<!tháng )(?<!thứ )(?<!giờ )(?<!kém )(?<![:/\d-])\b([1-9]|1[0-2])\s+"
               rf"(?={_PER}\b)", r"\1 giờ ", s)

    if re.search(rf"\b{_PER}\b", s):
        s = re.sub(r"\blúc\s+([1-9]|1[0-2])(\s+rưỡi)?\b(?!\s*(?:giờ|h\b|:|phút|tháng|/))",
                   lambda m: f"lúc {m.group(1)} giờ{m.group(2) or ''}", s)

    s = re.sub(r"\b(tiếng|giờ)\s+đồng\s+hồ\b", r"\1", s)

    s = re.sub(r"(?:^|(?<=\bsau )|(?<=\btrong ))tiếng\s+rưỡi\b", "90 phút", s)
    s = re.sub(r"\b(\d+)\s+ngày\s+rưỡi\b", lambda m: f"{int(m.group(1)) * 1440 + 720} phút", s)
    return _group_normalize(re.sub(r"\s+", " ", s).strip(), now)


def _calendar_add(e: str) -> str | None:

    from .temporal_ir import DT, DT_RE, _dt, _minutes

    m = re.fullmatch(rf"({DT})\s*([+-])\s*(\d+)\s*(tháng|năm|months?|years?)(?:\s*(?:,|và)?\s*(.+))?", e.strip(), re.I)
    if not m:
        return None
    a = _dt(DT_RE.match(m.group(1)))
    sign = 1 if m.group(7) == "+" else -1
    n = int(m.group(8)) * (12 if m.group(9).lower().startswith(("năm", "year")) else 1)
    out = _add_months(a, sign * n)
    if m.group(10):
        k = _minutes(m.group(10))
        if k is None:
            return None
        out += sign * timedelta(minutes=k)
    return out.isoformat()


def _convert(e: str, sub) -> str | None:

    from .temporal_ir import _fmt_exact, _minutes

    m = re.fullmatch(r"(.+?)\s*(?:→|->|=>|đổi\s+ra|đổi\s+sang|ra|sang)\s*(giờ|tiếng|ngày|tuần)", e.strip())
    if not m:
        return None
    inner, unit = m.group(1).strip(), m.group(2)
    n = None
    if re.search(r"\d{4}-\d{2}-\d{2}", inner):
        r = sub(inner)
        k = re.fullmatch(r"(-?\d+) phút", r or "")
        n = int(k.group(1)) if k else None
    else:
        n = _minutes(inner)
    if n is None:
        return None
    per = {"giờ": 60, "tiếng": 60, "ngày": 1440, "tuần": 10080}[unit]
    return f"{_fmt_exact(Fraction(n, per))} {unit}"


def _relative(s: str, now: datetime) -> str | None:

    from .temporal_ir import _minutes

    m = re.fullmatch(rf"(?:sau\s+)?(\d+)\s*(tháng|năm)\s+nữa|sau\s+(\d+)\s*(tháng|năm)", s)
    if m:
        n, u = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        return _add_months(now, int(n) * (12 if u == "năm" else 1)).isoformat()
    m = re.fullmatch(rf"(?:cách\s+đây|trước\s+đây)\s+(\d+)\s*({_DUR_UNIT})(?:\s+trước)?|(\d+)\s*({_DUR_UNIT})\s+trước(?:\s+đây)?", s)
    if m:
        n, u = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        if u in ("tháng", "năm"):
            return _add_months(now, -int(n) * (12 if u == "năm" else 1)).isoformat()
        k = _minutes(f"{n} {u}")
        return (now - timedelta(minutes=k)).isoformat() if k is not None else None
    return None


def _parse_iso(r: str | None) -> datetime | None:
    if not r or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}", r):
        return None
    return datetime.fromisoformat(r)


def _group_modules():
    """Luật nhóm, thứ tự compute: đời sống (ngày lễ đặc biệt, từ chối) -> lịch -> thời lượng -> giờ."""
    from . import temporal_more_calendar, temporal_more_clock, temporal_more_duration, temporal_more_life
    return (temporal_more_life, temporal_more_calendar, temporal_more_duration, temporal_more_clock)


def _group_normalize(s: str, now: datetime) -> str:
    """Luật viết lại của nhóm, chạy sau luật viết lại N*: lịch -> giờ -> đời sống."""
    from . import temporal_more_calendar, temporal_more_clock, temporal_more_life
    for mod in (temporal_more_calendar, temporal_more_clock, temporal_more_life):
        if hasattr(mod, "normalize"):
            s = mod.normalize(s, now)
    return s


def more_expr(expr: str, now: datetime, sub) -> tuple[str, str | None]:
    """("pass", expr) không luật nào khớp: đường cũ với chuỗi gốc; ("none", None) từ chối; ("value", kết quả) đã tính;
    ("rewrite", chuỗi mới) đường cũ đọc tiếp. ``sub(expr)`` = đường cũ (resolve_ctx không có cờ này) để tính một mốc con."""
    raw = expr.strip().replace("−", "-").replace("–", "-")
    low = raw.lower()

    for mod in _group_modules():
        r = mod.compute(expr.strip().lower(), now, sub)
        if r is not None:
            return r

    if re.search(r"\b(?:hoặc|hay\s+là|hay)\b", low):
        return "none", None
    if re.search(r"\bmai\s+mốt\b", low):
        return "none", None
    if _LUNAR.search(low):
        return "none", None
    if _DST_ZONE.search(low):
        return "none", None
    if not re.search(r"\d{4}-\d{2}-\d{2}|\btừ\b", low) and re.search(
            r"(?<![\d:t])(?<!giờ )(?<!h )\b\d{1,2}(?:[-–]|\s+(?:đến|tới)\s+)\d{1,2}\s*(?:giờ|h|g)\b", low):

        return "none", None
    m = re.fullmatch(r"(?:sau\s+)?(\d+)\s*(?:giây|s)\s+nữa", low)
    if m:
        return "value", (now + timedelta(seconds=int(m.group(1)))).isoformat()

    r = _calendar_add(raw)
    if r is not None:
        return "value", r
    r = _convert(low, sub)
    if r is not None:
        return "value", r
    s = _normalize(low, now)

    r = _relative(s, now)
    if r is not None:
        return "value", r

    m = re.fullmatch(r"(?:vào\s+|đúng\s+)?giờ\s+này\s+(.+)", s)
    if m:
        d = _parse_iso(sub(m.group(1)))
        if d is None:
            return "none", None
        return "value", d.replace(hour=now.hour, minute=now.minute, second=now.second).isoformat()

    m = re.fullmatch(r"(?:khoảng\s+)?(\d+\s*(?:phút|tiếng|giờ|ngày|tuần)(?:\s*(?:và\s+)?\d+\s*phút)?|\d+\s+phút)\s+(trước|sau)\s+(.+)", s)
    if m and re.search(r"\d|nay|mai|mốt|qua|thứ|chủ nhật", m.group(3)):
        from .temporal_ir import _minutes
        k = _minutes(m.group(1))
        base = _parse_iso(sub(m.group(3)))
        if k is None or base is None:
            return "none", None
        return "value", (base + (-1 if m.group(2) == "trước" else 1) * timedelta(minutes=k)).isoformat()

    m = re.fullmatch(r"(?:là\s+)?thứ\s+(?:mấy\s+)?(?:của\s+|vào\s+)?(.+?)|(.+?)\s+(?:là|vào)\s+thứ\s+mấy", s)
    if m:
        body = (m.group(1) or m.group(2)).strip()
        if not re.match(r"(?:hai|ba|tư|bốn|năm|sáu|bảy|\d{4}-)\b", body) and re.search(
                r"\d{1,2}\s*(?:/|tháng)\s*\d{1,2}|\b(?:ngày|mùng|mồng)\s+\d{1,2}\b|\b(?:mai|mốt|hôm nay|ngày kia|hôm qua)\b", body):
            d = _parse_iso(sub(body))
            if d is None:
                return "none", None
            return "value", f"{_WD_NAME[d.weekday()]}, {d.date().isoformat()}"

    for pat, off in _FIXED_ZONE:

        m = re.search(rf"\s*\b(?:theo\s+)?giờ\s+(?:{pat})\b", s) if pat != r"utc|gmt" else \
            re.search(r"\s*\(?\b(?:utc|gmt)\)?\s*$|\s*\bgiờ\s+(?:utc|gmt)\b", s)
        if m and re.search(r"\d", s[:m.start()] + s[m.end():]):
            local = _parse_iso(sub((s[:m.start()] + " " + s[m.end():]).strip()))
            if local is None:
                return "none", None
            wall = local.replace(tzinfo=timezone(timedelta(minutes=off)))
            return "value", wall.astimezone(now.tzinfo).isoformat()
    if s != _words_only(low):
        return "rewrite", s
    return "pass", expr


def _words_only(low: str) -> str:
    from .temporal_ir import _words_to_digits
    return re.sub(r"\s+", " ", _words_to_digits(low)).strip()


RULES = [
    ("A1", "từ chối", "có 'hoặc / hay': hai lựa chọn", "thứ bảy hoặc chủ nhật -> None"),
    ("A2", "từ chối", "'mai mốt' = một hôm nào đó", "mai mốt -> None"),
    ("A3", "từ chối", "ngày âm lịch: rằm, mùng N tết, tết nguyên đán, trung thu, giao thừa, tháng giêng / chạp, N âm",
     "rằm tháng giêng -> None"),
    ("A4", "từ chối", "múi giờ có giờ mùa hè: Mỹ, Anh, Pháp, Đức, Úc, châu Âu…", "9 giờ sáng giờ Mỹ -> None"),
    ("A5", "từ chối", "một khoảng giờ 'A-B giờ', 'A đến B giờ' không có chữ 'từ' (không phải một mốc)",
     "2-4 giờ chiều -> None (trước: 16:00)"),
    ("N16", "viết lại", "'giờ hơn / quá / linh / lẻ N (phút)' = 'giờ N'", "3 giờ hơn 10 phút chiều -> 15:10 (trước: 03:00)"),
    ("N17", "viết lại", "AM / PM: 12 am = 00:00, 12 pm = 12:00, 1–11 pm = +12 giờ", "11:30 pm -> 23:30 (trước: 11:30)"),
    ("N18", "viết lại", "ngày viết số: dd-mm-yyyy, dd.mm.yyyy, yyyy/mm/dd, yyyy.mm.dd, 'ngày dd.mm'; bỏ 'dương lịch'",
     "20-11-2026 -> 2026-11-20 (trước: −2017)"),
    ("N19", "viết lại", "'từ A đến B giờ <buổi>': đầu A dùng chung 'giờ <buổi>'", "từ 2 đến 4 giờ chiều -> 120 phút"),
    ("N20", "viết lại", "'N tiếng M nữa' = 'N tiếng M phút nữa'", "1 tiếng 30 nữa -> bây giờ + 90 phút"),
    ("V8", "tính", "'N giây nữa' = bây giờ + N giây", "30 giây nữa -> 10:00:30"),
    ("N1", "viết lại", "thứ viết số / tắt: thứ 2..7, T2..T7, CN, chủ nhựt", "thứ 6 tuần sau -> thứ sáu tuần sau"),
    ("N2", "viết lại", "khắc = 15 phút", "3 giờ kém một khắc chiều -> 14:45"),
    ("N3", "viết lại", "'giờ thiếu N' = 'giờ kém N'", "3 giờ thiếu 15 chiều -> 14:45"),
    ("N4", "viết lại", "'g' làm dấu giờ", "15g30 -> 15:30; 3g chiều -> 15:00"),
    ("N5", "viết lại", "12 giờ tối = 24 giờ = 12 giờ đêm = 00:00 ngày hôm sau", "12 giờ tối nay -> 00:00 mai"),
    ("N6", "viết lại", "buổi nói dài: buổi X, sáng sớm / rạng sáng / tảng sáng, xế chiều, chập tối / tối muộn, đêm khuya",
     "5 giờ rạng sáng mai -> 05:00 mai"),
    ("N7", "viết lại", "giờ không có chữ 'giờ' đứng ngay trước buổi (1..12)", "8 tối mai -> 20:00 mai"),
    ("N8", "viết lại", "'lúc N' khi câu có buổi", "tối nay lúc 8 -> 20:00"),
    ("N9", "viết lại", "'bữa nay / qua / kia / mai' (miền Nam) = hôm nay / qua / kia / mai; 'mơi' = 'mai' "
     "(ngày mơi, sáng mơi)", "bữa qua -> hôm qua; ngày mơi -> ngày mai"),
    ("N10", "viết lại", "'tuần sau thứ X' = 'thứ X tuần sau'; "
     "'thứ X tuần sau nữa / trước nữa' = ±14 ngày", "thứ hai tuần sau nữa -> thứ Hai sau 2 tuần"),
    ("N11", "viết lại", "năm nói bằng chữ; 'D tháng M năm nay / sau / tới / ngoái / trước'",
     "ngày 20 tháng 12 năm sau -> 2027-12-20"),
    ("N12", "viết lại", "ngày lễ dương lịch cố định: Tết dương, Valentine 14/2, 8/3, 30/4, 1/5, 1/6, Quốc khánh 2/9, "
     "20/10, Halloween 31/10, Nhà giáo 20/11, đêm Noel 24/12, Giáng sinh 25/12, giao thừa dương 31/12",
     "Noel 8 giờ tối -> 25/12 20:00"),
    ("N13", "viết lại", "thời lượng nói: tiếng rưỡi = 90 phút, N ngày rưỡi, 'tiếng đồng hồ'", "ba tiếng đồng hồ -> 180 phút"),
    ("N14", "viết lại", "bỏ hậu tố giờ Việt Nam (giờ VN / Hà Nội / Sài Gòn / HCM / GMT+7)", "3 giờ chiều giờ VN -> 15:00"),
    ("V1", "tính", "N tháng / năm nữa, sau N tháng; N <đơn vị> trước, cách đây N <đơn vị>", "3 ngày trước -> bây giờ − 3 ngày"),
    ("V2", "tính", "<ngày giờ> ± N tháng / năm theo lịch (cuối tháng thì kẹp)", "2026-01-31 + 1 tháng -> 2026-02-28"),
    ("V3", "tính", "đổi phút / hiệu hai mốc / thời lượng sang giờ, ngày, tuần", "180 phút → giờ -> 3 giờ"),
    ("V4", "tính", "'giờ này <ngày>' = giờ hiện tại của ngày đó", "giờ này ngày mai -> mai, cùng giờ"),
    ("V5", "tính", "'<thời lượng> trước / sau <mốc>'", "15 phút trước 3 giờ chiều -> 14:45"),
    ("V6", "tính", "thứ của một ngày nói ra", "20/11 là thứ mấy -> thứ sáu, 2026-11-20"),
    ("V7", "tính", "giờ ở múi giờ cố định (Nhật / Hàn +9, Trung Quốc / Singapore / Malaysia / Philippines +8, Thái / Lào / "
     "Campuchia / Indonesia +7, Myanmar +6:30, Ấn Độ +5:30, UTC / GMT 0) -> giờ của context", "3 giờ chiều giờ Nhật -> 13:00"),
]
