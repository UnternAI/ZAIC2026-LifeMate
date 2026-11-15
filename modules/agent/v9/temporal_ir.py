from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from fractions import Fraction

OPEN, CLOSE = "⟦", "⟧"
WD = ["thứ hai", "thứ ba", "thứ tư", "thứ năm", "thứ sáu", "thứ bảy", "chủ nhật"]
DT = r"(\d{4}-\d{2}-\d{2})(?:[T ](\d{1,2}):(\d{2})(?::(\d{2}))?)?\s*(Z|[+-]\d{2}:?\d{2})?"
DT_RE = re.compile(DT)
UNIT = {"phút": 1, "p": 1, "min": 1, "mins": 1, "minute": 1, "minutes": 1, "m": 1,
        "giờ": 60, "tiếng": 60, "h": 60, "hour": 60, "hours": 60, "g": 60,
        "ngày": 1440, "day": 1440, "days": 1440, "d": 1440, "tuần": 10080, "week": 10080, "weeks": 10080}
DUR_RE = re.compile(r"(\d+)\s*(phút|tiếng|giờ|ngày|tuần|minutes?|mins?|hours?|days?|weeks?|min|[hmdgp])\b", re.I)


DEFAULT_OFFSET = timedelta(hours=7)


def _dt(m, default: timedelta = DEFAULT_OFFSET) -> datetime:
    """``default`` = offset of a timestamp written without one."""
    d, hh, mm, ss, tz = m.groups()
    base = datetime.fromisoformat(d)
    if hh is not None:
        base = base.replace(hour=int(hh), minute=int(mm), second=int(ss or 0))
    if tz in (None, ""):
        off = default
    elif tz == "Z":
        off = timedelta(0)
    else:
        t = tz.replace(":", "")
        off = (1 if t[0] == "+" else -1) * timedelta(hours=int(t[1:3]), minutes=int(t[3:5]))
    return base.replace(tzinfo=timezone(off))


def _iso(d: datetime) -> str:
    s = d.isoformat()
    return s


def _spoken_durations(s: str) -> str:
    """Thời lượng nói kiểu "2 tiếng rưỡi", "nửa tiếng", "1,5 tiếng" -> "<n> phút". Chỉ "tiếng" đi với rưỡi ("9 giờ rưỡi" là giờ
    trong ngày, không phải thời lượng); số thập phân chỉ nhận khi ra số phút nguyên."""
    s = re.sub(r"(\d+)\s*tiếng\s+rưỡi\b", lambda m: f"{int(m.group(1)) * 60 + 30} phút", s, flags=re.I)
    s = re.sub(r"\bnửa\s+(?:tiếng|giờ)\b", "30 phút", s, flags=re.I)

    def dec(m):
        v = float(f"{m.group(1)}.{m.group(2)}") * 60
        return f"{int(v)} phút" if v == int(v) else m.group(0)
    return re.sub(r"(\d+)[.,](\d+)\s*(?:tiếng|giờ|h|hours?)\b", dec, s, flags=re.I)


def _minutes(s: str) -> int | None:
    s = _spoken_durations(s)
    found = DUR_RE.findall(s)
    if not found:
        return None
    rest = DUR_RE.sub("", s).strip(" ,và+-")
    if rest and not re.fullmatch(r"[\s,và]*", rest):
        return None
    return sum(int(n) * UNIT[u.lower()] for n, u in found)


def resolve(expr: str, default: timedelta = DEFAULT_OFFSET) -> str | None:
    """Không bao giờ ném lỗi: biểu thức hỏng (kể cả ngày không hợp lệ, số quá lớn) → None, không chèn gì. ``default`` là
    offset của mốc ISO không ghi offset (mặc định +07:00; resolve_ctx truyền offset của context)."""
    try:
        return _resolve(expr, default)
    except (ValueError, OverflowError, KeyError, IndexError, TypeError):
        return None


def _resolve(expr: str, default: timedelta = DEFAULT_OFFSET) -> str | None:
    e = expr.strip().replace("−", "-").replace("–", "-").replace("≤", "<=").replace("≥", ">=")
    m = re.fullmatch(r"thứ\s+(?:của\s+)?" + DT, e, re.I)
    if m:
        d = _dt(m, default)
        return f"{WD[d.weekday()]}, {d.date().isoformat()}"
    if not re.match(r"\d{4}-\d{2}-\d{2}", e):
        return _resolve_time_only(e)
    a = DT_RE.match(e)
    if not a or a.start() != 0:
        return None
    left, tail = _dt(a, default), e[a.end():].strip()
    m = re.match(r"(<=|>=|<|>|==|=)\s*", tail)
    if m:
        b = DT_RE.fullmatch(tail[m.end():].strip())
        if not b:
            return None
        right, op = _dt(b, default), m.group(1)
        ok = {"<": left < right, "<=": left <= right, ">": left > right, ">=": left >= right, "=": left == right, "==": left == right}[op]
        return "đúng" if ok else "sai"
    m = re.match(r"([+-])\s*", tail)
    if not m:
        return None
    rhs = tail[m.end():].strip()
    b = DT_RE.fullmatch(rhs)
    if b and m.group(1) == "-":
        diff = left - _dt(b, default)
        return f"{int(diff.total_seconds() // 60)} phút"
    n = _minutes(rhs)
    if n is None:
        return None
    return _iso(left + (1 if m.group(1) == "+" else -1) * timedelta(minutes=n))


TIME_RE = re.compile(r"(\d{1,2})\s*[:h]\s*(\d{2})(?!\d)")


def _hm(m) -> int:
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 24 or mi > 59:
        raise ValueError("giờ không hợp lệ")
    return h * 60 + mi


def _fmt_hm(total: int) -> str:
    day, r = divmod(total, 1440)
    s = f"{r // 60:02d}:{r % 60:02d}"
    return s + ("" if day == 0 else f" ({'+' if day > 0 else '-'}{abs(day)} ngày)")


def _resolve_time_only(e: str) -> str | None:


    iv = re.fullmatch(r"(\d{1,2}\s*[:h]\s*\d{2})\s*-\s*(\d{1,2}\s*[:h]\s*\d{2})\s*([+-])\s*(.+)", e)
    if iv:
        n = _minutes(iv.group(4))
        if n is not None:
            s0, e0 = _hm(TIME_RE.match(iv.group(1))), _hm(TIME_RE.match(iv.group(2)))
            d = n if iv.group(3) == "+" else -n
            return f"{_fmt_hm(s0 + d)}-{_fmt_hm(e0 + d)}"
    a = TIME_RE.match(e)
    if not a or a.start() != 0:
        return None
    left, tail = _hm(a), e[a.end():].strip()
    m = re.match(r"(<=|>=|<|>|==|=)\s*", tail)
    if m:
        b = TIME_RE.fullmatch(tail[m.end():].strip())
        if not b:
            return None
        right, op = _hm(b), m.group(1)
        ok = {"<": left < right, "<=": left <= right, ">": left > right, ">=": left >= right, "=": left == right, "==": left == right}[op]
        return "đúng" if ok else "sai"
    m = re.match(r"([+-])\s*", tail)
    if not m:
        return None
    rhs = tail[m.end():].strip()
    b = TIME_RE.fullmatch(rhs)
    if b and m.group(1) == "-":
        return f"{left - _hm(b)} phút"
    n = _minutes(rhs)
    if n is None:
        return None
    return _fmt_hm(left + (n if m.group(1) == "+" else -n))


_WDN = {"hai": 0, "ba": 1, "tư": 2, "bốn": 2, "năm": 3, "sáu": 4, "bảy": 5}
_NUMW = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6, "bảy": 7, "tám": 8,
         "chín": 9, "mười": 10}


def _words_to_digits(s: str) -> str:
    """'chín giờ kém mười lăm' -> '9 giờ kém 15'; giữ 'thứ năm', 'thứ hai'… (tên thứ) nguyên."""
    toks, out, i = s.split(), [], 0
    numw = set(_NUMW) | {"mươi", "trăm", "linh", "lẻ"}
    while i < len(toks):
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        is_year_word = toks[i] == "năm" and (re.fullmatch(r"\d{4}", nxt) or nxt in ("nay", "sau", "ngoái", "trước", "tới"))

        is_day_word = toks[i] == "mốt"
        if toks[i] in numw and not (out and out[-1] == "thứ") and not is_year_word and not is_day_word:
            j = i
            while j < len(toks) and toks[j] in numw:
                j += 1
            run, v = toks[i:j], None
            try:
                from .asr_post import _parse_sub1000
                v = _parse_sub1000(run)
            except Exception:
                v = None
            if v is None and all(w in _NUMW for w in run):
                v = int("".join(str(_NUMW[w] if _NUMW[w] < 10 else 10) for w in run)) if len(run) > 1 else _NUMW[run[0]]
            out.append(str(v) if v is not None else " ".join(run))
            i = j
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out)


_PERIOD = r"(?:sáng|trưa|chiều|tối|đêm|khuya)"

_DAY_WORDS = frozenset("thứ hai ba tư bốn năm sáu bảy chủ nhật này sau tới trước tuần hôm ngày mùng mồng tháng nay mai mốt "
                       "qua kia đó lúc vào".split())
_REL_DAY = re.compile(r"\b(?:ngày\s+)?hôm\s+trước\b|\btrước\s+hôm\b|\btrước\s+(?:đó\s+)?(?:một|1)\s+ngày\b|\b(?:ngày\s+)?hôm\s+sau\b|\bhôm\s+đó\b")


def _anchor(e: str, now: datetime, ext: bool = False) -> datetime | None:


    e = re.sub(r"(?<=\w )Mai\b", "_ten_", e)
    s = " " + re.sub(r"[,.;()]" if ext else r"[,.;]", " ", e.lower()) + " "
    day, found = now.date(), False
    iso = re.search(r"(\d{4})-(\d{2})-(\d{2})", s)
    m = re.search(r"(?:ngày|mùng|mồng)?\s*\b(\d{1,2})\s+tháng\s+(\d{1,2})(?:\s+năm\s+(\d{4}))?|(\d{1,2})/(\d{1,2})(?:/(\d{4}))?", s)
    rel = _REL_DAY.search(s) if ext else None
    if rel and not (iso or m):
        return None
    if ext and not rel and not (iso or m):
        if re.search(r"\bhôm\s+kia\b", s):
            day, found = now.date() - timedelta(days=2), True
        elif re.search(rf"\b{_PERIOD}\s+qua\b|\bqua\s+{_PERIOD}\b", s):
            day, found = now.date() - timedelta(days=1), True
    if found:
        pass
    elif iso:
        day, found = datetime(int(iso.group(1)), int(iso.group(2)), int(iso.group(3))).date(), True
        s = s[:iso.start()] + " " + s[iso.end():]
    elif m:
        d_, mo, y = (m.group(1), m.group(2), m.group(3)) if m.group(1) else (m.group(4), m.group(5), m.group(6))
        cand = datetime(int(y) if y else now.year, int(mo), int(d_)).date()
        if not y and cand < now.date():
            cand = cand.replace(year=now.year + 1)
        day, found = cand, True
    elif re.search(r"\b(?:hôm|ngày|mùng|mồng)\s+(\d{1,2})\b(?!\s*(?:giờ|h|:|phút|tiếng))|\b(\d{1,2})\s+tháng\s+(này|sau|tới)\b", s):
        dm = re.search(r"\b(?:hôm|ngày|mùng|mồng)\s+(\d{1,2})\b(?!\s*(?:giờ|h|:|phút|tiếng))|\b(\d{1,2})\s+tháng\s+(này|sau|tới)\b", s)
        dd = int(dm.group(1) or dm.group(2))
        nxt = (dm.group(3) in ("sau", "tới")) or bool(re.search(r"tháng\s+(sau|tới)", s))
        y, mo = now.year, now.month + (1 if nxt else 0)
        if mo > 12:
            y, mo = y + 1, 1
        cand = datetime(y, mo, dd).date()
        if not nxt and not re.search(r"tháng\s+này", s) and cand < now.date():
            mo2 = mo + 1 if mo < 12 else 1
            cand = datetime(y + (mo == 12), mo2, dd).date()
        day, found = cand, True
    elif re.search(r"\b(ngày mốt|mốt|ngày kia)\b", s):
        day, found = now.date() + timedelta(days=2), True
    elif re.search(r"\b(ngày mai|mai)\b", s):
        day, found = now.date() + timedelta(days=1), True
    elif re.search(r"\bhôm qua\b", s):
        day, found = now.date() - timedelta(days=1), True
    else:
        w = re.search(r"\b(?:thứ\s+(hai|ba|tư|bốn|năm|sáu|bảy)|(chủ nhật))\b(\s+(?:tuần\s+)?(này|sau|tới|trước))?", s)
        if w:
            wd = 6 if w.group(2) else _WDN[w.group(1)]
            monday = now.date() - timedelta(days=now.weekday())
            mod = w.group(4)
            day = monday + timedelta(days=wd + (7 if mod in ("sau", "tới") else -7 if mod == "trước" else 0))
            if mod is None and day < now.date():
                day += timedelta(days=7)
            found = True
        elif re.search(r"\b(hôm nay|nay)\b", s):
            found = True
    if rel and found:
        txt = rel.group(0)
        if "sau" in txt:
            day += timedelta(days=1)
        elif "trước" in txt:
            day -= timedelta(days=1)
        if iso:
            s = s.replace(iso.group(0), " ")
    t = re.search(r"(\d{1,2})\s*(?:giờ|h|:)(?:\s*(\d{1,2})(?!\d)|\s*(rưỡi))?(?:\s*phút)?(?:\s*kém\s*(\d{1,2})(?:\s*phút)?)?", s)
    if not t:
        t = re.search(r"\b(\d{1,2})\s+()(rưỡi)()(?=\s+(?:sáng|trưa|chiều|tối|đêm|khuya)\b)", s)
    per_lead = None
    if not t and ext:
        lead = re.search(r"\b(sáng|trưa|chiều|tối|đêm|khuya)\s+(?:(?:nay|mai|mốt|qua)\s+)?(\d{1,2})\s+rưỡi\b", s)
        num_at = lead.start(2) if lead else None
        if not lead:
            far_r = re.search(r"(?<!bữa )(?<!ăn )\b(sáng|trưa|chiều|tối|đêm|khuya)\s+((?:\S+\s+){1,6}?)(\d{1,2})\s+rưỡi\b", s)
            if far_r and sum(w not in _DAY_WORDS and not w.isdigit() for w in far_r.group(2).split()) <= 1:
                lead, num_at = far_r, far_r.start(3)
        if lead:
            per_lead = lead.group(1)
            t = re.compile(r"(\d{1,2})\s+()(rưỡi)()").match(s, num_at)
    if not t:
        return datetime(day.year, day.month, day.day, tzinfo=now.tzinfo) if found else None
    h, mi = int(t.group(1)), int(t.group(2) or 0) + (30 if t.group(3) else 0)
    if t.group(4):
        h, mi = h - 1, 60 - int(t.group(4))
        if mi == 60:
            h, mi = h + 1, 0

    PER = r"(sáng|trưa|chiều|tối|đêm|khuya)"
    mid = r"(?:nay\s+|mai\s+|mốt\s+|qua\s+)?" if ext else r"(?:nay\s+|mai\s+|mốt\s+)?"
    after = re.match(rf"\s*(?:\S+\s+)?{PER}\b", s[t.end():])
    before = re.search(rf"\b{PER}\s+{mid}(?:lúc\s+)?$", s[:t.start()])
    per = per_lead or (after.group(1) if after else before.group(1) if before else None)
    if per is None and ext:


        far = re.search(rf"(?<!bữa )(?<!ăn )\b{PER}\s+((?:\S+\s+){{1,6}}?)$", s[:t.start()])
        if far and sum(w not in _DAY_WORDS and not w.isdigit() for w in far.group(2).split()) <= 1:
            per = far.group(1)
    shift = 0
    if per in ("chiều", "tối") and h < 12:
        h += 12
    elif per == "trưa" and 1 <= h <= 4:
        h += 12
    elif per in ("đêm", "khuya"):
        if 6 <= h <= 11:
            h += 12
        elif h == 12:
            h, shift = 0, 1
        elif h <= 5:
            shift = 1
    if h > 23 or mi > 59 or h < 0:
        return None
    base = datetime(day.year, day.month, day.day, h, mi, tzinfo=now.tzinfo)
    return base + timedelta(days=shift)


_NUM = r"\d+(?:[.,]\d+)?"
_NUM_UNIT = r"(?:phút|giây|giờ|tiếng|ngày|kwh|km|kg|đ|đồng|vnd|%|độ|°c|lít|người|chiếc|cái|lần|m|cm)"
_NUM_EXPR = re.compile(rf"^[\s(]*{_NUM}(?:\s*{_NUM_UNIT})?(?:\s*(?:[-+*/×x÷]|<=|>=|==|<|>|=)\s*\(?\s*{_NUM}(?:\s*{_NUM_UNIT})?\s*\)?)+\s*$", re.I)


def _num_value(tok: str) -> float:
    return float(tok.replace(",", "."))


def _fmt_num(v: float) -> str:
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f"{v:.6f}".rstrip("0").rstrip(".")


def _resolve_numeric(e: str) -> str | None:

    if not _NUM_EXPR.match(e) or re.search(r"\d{4}-\d{1,2}-\d{1,2}|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b(?!\s*[a-zđ])", e):
        return None
    units = {u.lower() for u in re.findall(rf"{_NUM}\s*({_NUM_UNIT})\b", e, re.I)}
    if len(units) > 1 or (units and re.search(r"[*/×x÷]", re.sub(rf"{_NUM}\s*[a-zđ%°]+", "", e, flags=re.I))):
        return None
    s = re.sub(rf"({_NUM})\s*{_NUM_UNIT}\b", r"\1", e, flags=re.I).replace("×", "*").replace("÷", "/")
    s = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", s)
    s = re.sub(r"(?<![<>=])=(?!=)", "==", s)
    s = re.sub(_NUM, lambda m: repr(_num_value(m.group(0))), s)
    import ast
    tree = ast.parse(s.strip(), mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div,
               ast.USub, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq)
    if not all(isinstance(n, allowed) for n in ast.walk(tree)):
        return None
    v = eval(compile(tree, "<num>", "eval"), {"__builtins__": {}}, {})
    if isinstance(v, bool):
        return "đúng" if v else "sai"
    return _fmt_num(float(v))


_CMP = r"(?:<=|>=|==|<|>)"
_MONEY = {"tỷ": 10**9, "tỉ": 10**9, "triệu": 10**6, "nghìn": 10**3, "ngàn": 10**3}

_CONV = {"mm": ("len", 1), "cm": ("len", 10), "m": ("len", 1000), "km": ("len", 10**6),
         "g": ("mass", 1), "kg": ("mass", 1000), "ml": ("vol", 1), "l": ("vol", 1000), "lít": ("vol", 1000)}


def _fmt_exact(v: Fraction) -> str:

    from decimal import Decimal, localcontext

    with localcontext() as ctx:
        ctx.prec = len(str(abs(v.numerator))) + len(str(v.denominator)) + 2
        result = format(Decimal(v.numerator) / Decimal(v.denominator), "f")
    return result.rstrip("0").rstrip(".") if "." in result else result


def _money_value(text: str) -> Fraction | None:


    if re.sub(r"\d+(?:[.,]\d+)?|[^\W\d_]+|\s+", "", text):
        return None
    toks = re.findall(r"\d+(?:[.,]\d+)?|[^\W\d_]+", text.lower())
    total, i, last_unit = Fraction(0), 0, None
    while i < len(toks):
        num = toks[i]
        if not re.fullmatch(r"\d+(?:[.,]\d+)?", num):
            return None
        if re.fullmatch(r"\d+\.\d{3}", num):
            return None
        unit = toks[i + 1] if i + 1 < len(toks) else None
        if unit in _MONEY:
            if last_unit is not None and _MONEY[unit] >= _MONEY[last_unit]:
                return None
            total += Fraction(num.replace(",", ".")) * _MONEY[unit]
            last_unit, i = unit, i + 2
        elif unit is None and last_unit in ("nghìn", "ngàn") and "," not in num and "." not in num and int(num) < 1000:
            total += int(num)
            i += 1
        else:
            return None
    return total if last_unit is not None else None


def _numeric_more(e: str) -> str | None:

    e = e.strip()
    m = re.fullmatch(rf"(?:\d{{4}}-\d{{2}}-\d{{2}}(?:T[\d:+\-]+)?(?:\s*:\s*|\s+[^\W\d_]+(?:\s+[^\W\d_]+)?\s+)|[^\W\d_][^:<>=\d]{{0,30}}:\s*)"
                     rf"({_NUM}\s*[^\W\d_%°]*\s*{_CMP}\s*{_NUM}\s*[^\W\d_%°]*)", e)
    if m:
        return _numeric_more(m.group(1)) or _resolve_numeric(m.group(1))
    m = re.fullmatch(rf"(.+?{_CMP}.+?)\s*\(([^()]*)\)", e)
    if m and not re.search(r"\d", m.group(2)):
        return _resolve_numeric(m.group(1).strip()) or _numeric_more(m.group(1).strip())
    if re.search(r"tỷ|tỉ|triệu|nghìn|ngàn", e, re.I):
        parts = re.split(rf"\s*({_CMP}|[-+])\s*", e)
        if len(parts) == 3:
            a, op, b = _money_value(parts[0]), parts[1], _money_value(parts[2])
            if a is None or b is None:
                return None
            if op in ("+", "-"):
                return _fmt_exact(a + b if op == "+" else a - b)
            ok = {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "=": a == b, "==": a == b}[op]
            return "đúng" if ok else "sai"
        return None
    m = re.fullmatch(rf"({_NUM})\s*([^\W\d_]+)\s*({_CMP})\s*({_NUM})\s*([^\W\d_]+)", e)
    if m and m.group(2).lower() == m.group(5).lower():
        a, op, b = Fraction(m.group(1).replace(",", ".")), m.group(3), Fraction(m.group(4).replace(",", "."))
        ok = {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b, "=": a == b, "==": a == b}[op]
        return "đúng" if ok else "sai"

    m = re.fullmatch(rf"({_NUM})\s*(?:đ|đồng|vnd)?\s*/\s*([^\W\d_]+)\s*[×x*]\s*({_NUM})\s*([^\W\d_]+)", e, re.I)
    if m and m.group(4).lower() == m.group(2).lower():
        return _fmt_exact(Fraction(m.group(1).replace(",", ".")) * Fraction(m.group(3).replace(",", ".")))
    m = re.fullmatch(rf"({_NUM})\s*([a-zA-Zí]+)\s*(?:→|->|=>|sang|ra)\s*([a-zA-Zí]+)", e)
    if m and m.group(2).lower() in _CONV and m.group(3).lower() in _CONV:
        (ka, fa), (kb, fb) = _CONV[m.group(2).lower()], _CONV[m.group(3).lower()]
        if ka == kb:
            value = Fraction(m.group(1).replace(",", ".")) * fa / fb
            return f"{_fmt_exact(value)} {m.group(3).lower()}"
    return None


def _dialect(e: str) -> str:

    e = re.sub(r"\b(sáng|trưa|chiều|tối|đêm|khuya|hôm|bữa|tuần|tháng|năm)\s+ni\b", r"\1 nay", e, flags=re.I)
    return re.sub(r"\b(?:bây\s+)?chừ\b", "bây giờ", e, flags=re.I)


def _from_now(e: str, now: datetime) -> str | None:
    """"25 phút nữa", "một tiếng nữa", "2 giờ nữa", "30 phút (kể) từ bây giờ" -> now + duration; "<ISO> ± N giây"."""
    m = re.fullmatch(rf"({DT})\s*([+-])\s*(\d+)\s*(?:giây|s|secs?|seconds?)", e.strip(), re.I)
    if m:
        a = DT_RE.match(m.group(1))
        return _iso(_dt(a, now.utcoffset()) + (1 if m.group(7) == "+" else -1) * timedelta(seconds=int(m.group(8))))
    s = _words_to_digits(e.strip().lower())
    m = re.fullmatch(r"(?:sau\s+)?(.+?)\s+(?:nữa|(?:kể\s+)?từ\s+(?:bây giờ|lúc này|hiện tại))", s)
    if m:
        positive = _spoken_durations(m.group(1))
        if not re.fullmatch(rf"{DUR_RE.pattern}(?:\s*(?:,\s*|và\s+)?{DUR_RE.pattern})*", positive, re.I):
            return None
        n = _minutes(positive)
        if n is not None:
            return _iso(now + timedelta(minutes=n))
    return None


_TO_MIN = re.compile(r"\s*(?:→|->|=>|ra|đổi ra|sang|to|in)\s*(?:phút|minutes?)\s*$", re.I)
_ARROW = re.compile(r"\s*(?:→|->)\s*")
_SPAN_WORD = re.compile(r"\s+(?:tới|đến|to|until)\s+", re.I)
_HM_LEAD = re.compile(r"^\s*\d{1,2}\s*(?:giờ|h|:)\s*(?:\d{1,2}\s*(?:phút)?|rưỡi)?(?:\s*kém\s*\d{1,2}(?:\s*phút)?)?")


def _span_parts(e: str) -> list[str] | None:

    if _ARROW.search(e):
        parts = _ARROW.split(e)
        return parts if len(parts) == 2 else None
    if re.search(r"\b(?:từ|from)\b", e):
        parts = _SPAN_WORD.split(e)
        return parts if len(parts) == 2 else None
    return None


def _resolve_ext(expr: str, now: datetime) -> str | None:

    raw = expr.strip().replace("−", "-").replace("–", "-").replace("≤", "<=").replace("≥", ">=")
    r = _resolve_numeric(raw)
    if r is not None:
        return r
    r = _numeric_more(raw) or _from_now(raw, now)
    if r is not None:
        return r
    if DT_RE.match(raw) and "(" in raw:
        r = resolve(re.sub(r"\([^)]*\)", " ", raw))
        if r is not None:
            return r
    e = _words_to_digits(raw.lower())
    dur = _TO_MIN.sub("", e).strip()
    n = _minutes(dur)

    if n is not None and (dur != e or not re.search(r"\bgiờ\b|\d\s*[hg]\b", dur)):
        return f"{n} phút"
    parts = _span_parts(e)
    if parts and DT_RE.fullmatch(parts[1].strip().upper()) and re.search(r"T\d", parts[1].upper()):

        hm = TIME_RE.fullmatch(parts[0].strip())
        right = _dt(DT_RE.fullmatch(parts[1].strip().upper()))
        if hm and (int(hm.group(1)), int(hm.group(2))) == (right.hour, right.minute):
            return _iso(right)
    if parts:
        lead = re.match(r"^(.*?)\b(?:từ|from)\s+", parts[0])
        ctx = (lead.group(1) if lead else "").strip()
        a_txt = (parts[0][lead.end():] if lead else parts[0]).strip()
        b_txt = parts[1].strip()
        tail_ctx = _HM_LEAD.sub("", b_txt).strip()

        def at(txt: str):
            d = DT_RE.fullmatch(txt.strip().upper())
            if d:
                return _dt(d)
            if re.fullmatch(r"\s*(?:bây giờ|hiện tại|now)\s*", txt):
                return now
            if not re.search(r"\d", txt):
                return None
            extra = "" if (not tail_ctx or tail_ctx in txt) else tail_ctx
            return _anchor(" ".join(x for x in (ctx, txt, extra) if x), now, ext=True)
        a, b = at(a_txt), at(b_txt)
        if a is None or b is None:
            return None
        return f"{int((b - a).total_seconds() // 60)} phút"
    return None


def _is_span(expr: str) -> bool:
    return _span_parts(_words_to_digits(expr.strip().lower())) is not None


def _resolve_spoken(expr: str, now: datetime, ext: bool = False) -> str | None:
    e = _words_to_digits(expr.strip().lower().replace("−", "-").replace("–", "-"))
    to_sec = bool(re.search(r"(→|->|=>|ra|đổi ra|sang)\s*giây\s*$", e))
    e = re.sub(r"(→|->|=>|ra|đổi ra|sang)\s*giây\s*$", "", e).strip()

    def out_min(n: int) -> str:
        return f"{n * 60} giây" if to_sec else f"{n} phút"

    n = _minutes(e)
    if n is not None and to_sec:
        return out_min(n)
    if ext and re.search(r"\d+\s*(?:giờ|h|rưỡi|:\s*\d{2}|phút)?[^\d]{0,12}?\s(?:tới|đến)\s+\d", e):
        return None
    now_tok = r"(bây giờ|hiện tại|now)"
    m = re.fullmatch(rf"(.+?)\s*-\s*{now_tok}", e)
    if m:
        a = _anchor(m.group(1), now, ext)
        return out_min(int((a - now).total_seconds() // 60)) if a else None
    m = re.fullmatch(rf"{now_tok}\s*([+-])\s*(.+)", e)
    if m:
        k = _minutes(m.group(3))
        return _iso(now + (1 if m.group(2) == "+" else -1) * timedelta(minutes=k)) if k is not None else None
    m = re.fullmatch(r"(.+?)\s+([+-])\s+(.+)", e)
    if m and m.group(2) == "-" and _minutes(m.group(3)) is None:
        a1, a2 = _anchor(m.group(1), now, ext), _anchor(m.group(3), now, ext)
        if a1 and a2:
            return out_min(int((a1 - a2).total_seconds() // 60))
    if m and _minutes(m.group(3)) is not None:
        a = _anchor(m.group(1), now, ext)
        if a is None:
            return None
        return _iso(a + (1 if m.group(2) == "+" else -1) * timedelta(minutes=_minutes(m.group(3))))
    if m and m.group(2) == "+":
        return None
    a = _anchor(e, now, ext)
    return _iso(a) if a else None


def now_from_prompt(text: str) -> datetime | None:
    """Lấy 'Bây giờ: <ISO>' trong BẢNG THỜI GIAN của system prompt."""
    m = re.search(r"Bây giờ:\s*(" + DT + ")", text)
    return _dt(DT_RE.match(m.group(1))) if m else None


_FX_WD = r"(?:thứ\s+(hai|ba|tư|bốn|năm|sáu|bảy)|(chủ\s+nhật))"
_FX_ORD = {"đầu tiên": 1, "thứ nhất": 1, "thứ hai": 2, "thứ ba": 3, "thứ tư": 4, "cuối cùng": -1, "cuối": -1}
_FX_MON = r"(?:\s+(này|sau|tới|trước|\d{1,2}))?"
_FX_ORDINAL = re.compile(rf"\b{_FX_WD}\s+(đầu\s+tiên|thứ\s+nhất|thứ\s+hai|thứ\s+ba|thứ\s+tư|cuối\s+cùng|cuối)\s+(?:của\s+|trong\s+)?"
                         rf"tháng{_FX_MON}\b")
_FX_LASTDAY = re.compile(rf"\bngày\s+cuối(?:\s+cùng)?\s+(?:của\s+)?tháng{_FX_MON}\b")
_FX_ENDMONTH = re.compile(r"\bcuối\s+tháng\b")
_FX_WEEKSTART = re.compile(r"\bđầu\s+tuần\s+(này|sau|tới|trước)\b")
_FX_MONSTART = re.compile(rf"\bđầu\s+tháng\s+(này|sau|tới|trước|\d{{1,2}})\b")
_FX_WEEKEND = re.compile(r"\bcuối\s+tuần\b")
_FX_WEEKREL = re.compile(r"\btuần\s+(?:sau|tới|trước)\b")
_FX_MONREL = re.compile(r"\btháng\s+(?:sau|tới|trước)\b")
_FX_THAT_DAY = re.compile(r"\b(?:ngày\s+)?(?:hôm|ngày)\s+(?:đó|ấy)\b")
_FX_MIDNIGHT = re.compile(r"\bnửa\s+đêm\b")
_FX_EXPLICIT_DAY = re.compile(r"\d{4}-\d{2}-\d{2}|\b\d{1,2}\s*/\s*\d{1,2}\b|\b(?:ngày|mùng|mồng)\s+\d{1,2}\b|\b\d{1,2}\s+tháng\b"
                              r"|\b(?:hôm\s+nay|nay|mai|mốt|ngày\s+kia|hôm\s+qua|hôm\s+kia|qua)\b|" + _FX_WD)


def _fx_month(now: datetime, mod: str | None) -> tuple[int, int, bool]:
    """(năm, tháng, có_năm_rõ) của "tháng [này|sau|tới|trước|N]"; tháng N không nói năm: năm nay."""
    y, mo = now.year, now.month
    if mod in ("sau", "tới"):
        y, mo = (y + 1, 1) if mo == 12 else (y, mo + 1)
    elif mod == "trước":
        y, mo = (y - 1, 12) if mo == 1 else (y, mo - 1)
    elif mod and mod.isdigit():
        if not 1 <= int(mod) <= 12:
            raise ValueError("tháng ngoài 1..12")
        return y, int(mod), False
    return y, mo, True


def _fx_month_len(y: int, mo: int) -> int:
    nxt = datetime(y + 1, 1, 1) if mo == 12 else datetime(y, mo + 1, 1)
    return (nxt - timedelta(days=1)).day


def _fx_nth_weekday(y: int, mo: int, wd: int, n: int):
    if n > 0:
        first = datetime(y, mo, 1).date()
        d = first + timedelta(days=(wd - first.weekday()) % 7 + 7 * (n - 1))
        return d if d.month == mo else None
    last = datetime(y, mo, _fx_month_len(y, mo)).date()
    return last - timedelta(days=(last.weekday() - wd) % 7)


def fix_expr(expr: str, now: datetime, ref_dates: list | None = None) -> tuple[bool, str | None]:
    """Luật 1–5 ở trên. Trả (False, expr) khi không luật nào khớp (giữ đường cũ, từng byte), (True, None) khi phải trả None,
    (True, <biểu thức mới>) khi đã thay cụm bằng ngày ISO để đường cũ đọc tiếp phần giờ."""
    s = _words_to_digits(expr.strip().lower())
    hit = False

    def iso(d) -> str:
        return f"{d.year:04d}-{d.month:02d}-{d.day:02d}"

    m = _FX_ORDINAL.search(s)
    if m:
        wd = 6 if m.group(2) else _WDN[m.group(1)]
        y, mo, explicit = _fx_month(now, m.group(4))
        n = _FX_ORD[re.sub(r"\s+", " ", m.group(3))]
        d = _fx_nth_weekday(y, mo, wd, n)
        if d is not None and not explicit and d < now.date():
            d = _fx_nth_weekday(y + 1, mo, wd, n)
        if d is None:
            return True, None
        s, hit = s[:m.start()] + iso(d) + s[m.end():], True
    m = _FX_LASTDAY.search(s)
    if m:
        y, mo, explicit = _fx_month(now, m.group(1))
        d = datetime(y, mo, _fx_month_len(y, mo)).date()
        if not explicit and d < now.date():
            d = datetime(y + 1, mo, _fx_month_len(y + 1, mo)).date()
        s, hit = s[:m.start()] + iso(d) + s[m.end():], True
    if _FX_ENDMONTH.search(s):
        return True, None
    m = _FX_WEEKSTART.search(s)
    if m:
        mon = now.date() - timedelta(days=now.weekday())
        mon += timedelta(days={"này": 0, "sau": 7, "tới": 7, "trước": -7}[m.group(1)])
        s, hit = s[:m.start()] + iso(mon) + s[m.end():], True
    m = _FX_MONSTART.search(s)
    if m:
        y, mo, explicit = _fx_month(now, m.group(1))
        d = datetime(y, mo, 1).date()
        if not explicit and datetime(y, mo, _fx_month_len(y, mo)).date() < now.date():
            d = datetime(y + 1, mo, 1).date()
        s, hit = s[:m.start()] + iso(d) + s[m.end():], True
    rest = _FX_WEEKREL.sub(" ", _FX_MONREL.sub(" ", _FX_WEEKEND.sub(" ", s)))
    has_day = bool(_FX_EXPLICIT_DAY.search(rest) or re.search(r"\b\d{1,2}\s+tháng\s+(?:sau|tới|này)\b", s))
    if (_FX_WEEKEND.search(s) or _FX_WEEKREL.search(s) or _FX_MONREL.search(s)) and not has_day:
        return True, None
    m = _FX_THAT_DAY.search(s)
    if m and not _FX_EXPLICIT_DAY.search(s[:m.start()] + " " + s[m.end():]):
        days = sorted({d for d in (ref_dates or [])})
        if len(days) != 1:
            return True, None
        s, hit = s[:m.start()] + iso(days[0]) + s[m.end():], True
    if _FX_MIDNIGHT.search(s):
        s, hit = _FX_MIDNIGHT.sub("12 giờ đêm", s), True
    return (True, re.sub(r"\s+", " ", s).strip()) if hit else (False, expr)


def resolve_ctx(expr: str, now: datetime | None, ext: bool = False, fix: bool = False,
                ref_dates: list | None = None, more: bool = False) -> str | None:
    """Như resolve_ctx_base; ``fix`` (V9_TEMPORAL_IR_FIX) chạy fix_expr trước. ref_dates: ngày (date) mà resolver đã giải
    trong cùng lượt sinh (chỉ dùng cho "hôm đó"). ``more`` (V9_TEMPORAL_IR_MORE, mặc định tắt): luật văn nói của
    temporal_more.more_expr chạy trước; không luật nào khớp thì đi đúng đường cũ với chuỗi gốc."""
    if more and now is not None:
        from .temporal_more import more_expr
        try:
            kind, val = more_expr(expr, now, lambda ex: resolve_ctx(ex, now, ext=ext, fix=fix, ref_dates=ref_dates))
        except (ValueError, OverflowError, KeyError, IndexError, TypeError, ZeroDivisionError):
            return None
        if kind == "none":
            return None
        if kind == "value":
            return val
        expr = val
    if fix and now is not None:
        try:
            handled, new = fix_expr(expr, now, ref_dates)
        except (ValueError, OverflowError, KeyError):
            return None
        if handled:
            return None if new is None else resolve_ctx_base(new, now, ext=ext)
    return resolve_ctx_base(expr, now, ext=ext)


def resolve_ctx_base(expr: str, now: datetime | None, ext: bool = False) -> str | None:

    offset = now.utcoffset() if now is not None else None
    if ext:
        expr = _dialect(expr)
    r = resolve(expr) if offset is None else resolve(expr, offset)
    if r is not None:
        return r
    if ext:
        try:
            num = expr.strip().replace("≤", "<=").replace("≥", ">=")
            x = _resolve_ext(expr, now) if now is not None else (_resolve_numeric(num) or _numeric_more(num))
        except (ValueError, OverflowError, KeyError, IndexError, TypeError, SyntaxError, ZeroDivisionError):
            x = None
        relative = re.search(r"(?:nữa|(?:kể\s+)?từ\s+(?:bây giờ|lúc này|hiện tại))$", expr.strip(), re.I)
        if x is not None or now is None or _is_span(expr) or relative or re.search(r"[×*÷]|/\s*(?:giờ|tiếng|phút|ngày)", expr):
            return x
    if now is None:
        return None
    try:
        return _resolve_spoken(expr, now, ext=ext)
    except (ValueError, OverflowError, KeyError, IndexError, TypeError):
        return None


def rewrite_last(text: str, solver=None) -> str | None:
    """text kết thúc bằng "⟧": viết lại "⟦…⟧" cuối thành "⟦<biểu thức>⟧ = <kết quả>", BỎ phần "= …" model tự điền bên trong ngoặc
    (model hay tự tính nhẩm sai). Không tính được → None (giữ nguyên text)."""
    solver = solver or resolve
    if not text.endswith(CLOSE):
        return None
    i = text.rfind(OPEN)
    if i < 0:
        return None
    inner = text[i + 1:-1]

    m = re.search(r"(?<![<>=!])=(?![=>])", inner)
    expr = inner[:m.start()] if m else inner
    res = solver(expr)
    if res is None:
        return None
    return f"{text[:i]}{OPEN}{expr.strip()}{CLOSE} = {res}"


def last_expr(text: str) -> str | None:
    """Biểu thức của "⟦…⟧" cuối cùng nếu text kết thúc bằng ⟧."""
    if not text.endswith(CLOSE):
        return None
    i = text.rfind(OPEN)
    return text[i + 1:-1] if i >= 0 else None


IR_RULE = ("\n\n# Tính ngày giờ\nKhi cần tính hoặc so sánh ngày giờ (cộng / trừ thời lượng, khoảng cách giữa hai mốc, so sánh, thứ "
           "trong tuần), KHÔNG tự tính nhẩm: viết phép tính trong ⟦…⟧ với ngày giờ đầy đủ; hệ thống điền kết quả ngay sau dấu ⟧, "
           "hãy dùng đúng kết quả đó. Các dạng:\n"
           "- ⟦2026-11-23T23:30 + 150 phút⟧ = 2026-11-24T02:00:00+07:00\n"
           "- ⟦2026-11-23T11:40 - 2026-11-23T08:40⟧ = 180 phút\n"
           "- ⟦2026-11-23T16:30 < 2026-11-23T17:00⟧ = đúng\n"
           "- ⟦thứ 2026-11-26⟧ = thứ năm, 2026-11-26")
