import re
from datetime import datetime, timedelta

_P = r"(?:sáng|trưa|chiều|tối|đêm|khuya)"
_PC = r"(sáng|trưa|chiều|tối|đêm|khuya)"
_ALLOWED = {
    "sáng": set(range(0, 12)),
    "trưa": set(range(10, 17)) | {1, 2, 3, 4},
    "chiều": set(range(1, 10)) | set(range(12, 19)),
    "tối": set(range(5, 13)) | set(range(17, 24)),
    "đêm": set(range(0, 13)) | set(range(18, 24)),
    "khuya": set(range(0, 6)) | set(range(9, 13)) | set(range(21, 24)),
}

_TOK = re.compile(r"(?<![\d:t/.\-])(\d{1,2})(?:\s*(?:giờ|h(?![a-zà-ỹ])|:(?=\d{2}))(?:\s*\d{1,2}(?!\d)|\s*rưỡi)?(?:\s*phút)?"
                  r"(?:\s*kém\s*\d{1,2}(?:\s*phút)?)?|\s+rưỡi\b)")
_DAYW = re.compile(r"\d{4}-\d{2}-\d{2}|\b\d{1,2}\s*/\s*\d{1,2}\b|\b(?:ngày|mùng|mồng|hôm|thứ|chủ\s+nhật|tuần|tháng)\b"
                   r"|\b(?:nay|mai|mốt|qua|kia)\b")
_ARITH = re.compile(r"[+→<>=]|->|\s-\s|\b(?:từ|đến|tới|trước|sau|nữa|trong)\b")


_SYN = [
    (r"\b(?:chạng\s+vạng|chập\s+choạng|nhá\s+nhem|sẩm|xẩm)(?:\s+tối)?\b|\bđầu\s+hôm\b|\btối\s+mịt\b|\bban\s+tối\b", "tối"),
    (r"\b(?:hừng|rạng)\s+đông\b|\bbình\s+minh\b|\btờ\s+mờ\s+sáng\b|\b(?:sáng\s+)?tinh\s+(?:mơ|sương)\b"
     r"|\btang\s+tảng\s+sáng\b|\bsáng\s+bảnh\s+mắt\b|\bban\s+sáng\b", "sáng"),
    (r"\b(?:xế|quá|giữa|ban)\s+trưa\b|\btrưa\s+trật\b|\b(?:trưa\s+)?đứng\s+bóng\b|\bgiấc\s+trưa\b", "trưa"),
    (r"\bban\s+chiều\b", "chiều"),
    (r"\bban\s+đêm\b", "đêm"),
    (r"\bnửa\s+(?:buổi\s+)?(sáng|chiều)\b", r"\1"),
]


def normalize(s, now):
    for pat, rep in _SYN:
        s = re.sub(pat, rep, s)
    s = re.sub(rf"\b{_PC}(?:\s+\1)+\b", r"\1", s)
    s = re.sub(r"\bhồi\s+hôm\b", "đêm qua", s)
    s = re.sub(r"\blúc\s+(\d{1,2})\s+tiếng\b(?!\s+(?:nữa|trước|sau|đồng))", r"lúc \1 giờ", s)
    s = re.sub(r"\blúc\s+(\d{1,2})\s+giờ\s+tiếng\b", r"lúc \1 giờ", s)

    s = re.sub(rf"\b(\d{{1,2}})\s*(giờ|h)\s+{_PC}\s+(\d{{1,2}})\s*phút\b(?!\s*(?:nữa|trước|sau))", r"\1 giờ \4 phút \3", s)
    s = re.sub(rf"\b(\d{{1,2}})\s*(giờ|h)\s+{_PC}\s+rưỡi\b", r"\1 giờ rưỡi \3", s)

    s = re.sub(r"\b([01]?\d|2[0-3])\s*g\s+([0-5]\d)\b(?!\s*(?:g|kg|giờ|phút))", r"\1 giờ \2", s)
    s = re.sub(r"\b(\d{1,2})\s*g\s+kém\b", r"\1 giờ kém", s)

    s = re.sub(r"^(sau\s+)?giờ\s+rưỡi\s+nữa$", "90 phút nữa", s)
    s = re.sub(r"(^|\bsau\s)\s*(\d+)\s+giờ\s+rưỡi\s+nữa\b", r"\1\2 tiếng rưỡi nữa", s)
    s = re.sub(r"\+\s*(\d+)\s+giờ\s+rưỡi\b", r"+ \1 tiếng rưỡi", s)
    if re.match(r"\d{4}-\d{2}-\d{2}", s):
        s = re.sub(r"-\s*(\d+)\s+giờ\s+rưỡi\b", r"- \1 tiếng rưỡi", s)

    s = re.sub(r"\b12\s*(giờ|h)?\s*(\d{1,2}(?:\s*phút)?|rưỡi)\s+tối\b", lambda m: f"12 {m.group(1) or ''} {m.group(2)} đêm", s)
    s = re.sub(r"\btối\s+((?:nay|mai|mốt|qua)\s+)?(lúc\s+)?(?=12\s*(?:giờ|h)\b(?!\s*kém))", r"đêm \1\2", s)
    return re.sub(r"\s+", " ", s).strip()


def _canon(raw, now):
    import modules.agent.v9.temporal_more as tm
    from modules.agent.v9.temporal_ir import _dialect
    return normalize(tm._normalize(_dialect(raw).lower(), now), now)


def _iso(r):
    if not r or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}[+-]\d{2}:\d{2}", r):
        return None
    return datetime.fromisoformat(r)


def _period_of(c, t):

    after = re.match(rf"\s*{_PC}\b", c[t.end():]) or re.match(rf"\s*(?!ăn\s|bữa\s)(?:\S+\s+){_PC}\b", c[t.end():])
    if after:
        return after.group(1)
    before = re.search(rf"\b{_PC}\s+(?:nay\s+|mai\s+|mốt\s+|qua\s+)?(?:lúc\s+)?$", c[:t.start()])
    return before.group(1) if before else None


def _mismatch(c):

    if not re.search(rf"\b{_P}\b", c):
        return False
    for t in _TOK.finditer(c):
        per = _period_of(c, t)
        if per is None:
            continue
        h = int(t.group(1))
        if per == "sáng" and h == 12:
            return True
        if h not in _ALLOWED[per]:
            return True
    return False


_VAGUE = [
    r"\b\d{1,2}\s*(?:giờ|h)\s+(?:\d{1,2}\s+)?(?:mấy|gì\s+đó|gì)\b",
    r"\bmấy\s+giờ\b",
    r"\b\d{1,2}\s*(?:giờ|h)\s+hơn\b(?!\s*\d)",
    r"\b\d{1,2}\s*(?:giờ|h)\s+kém(?!\s*\d)",
    rf"\b\d{{1,2}}\s*(?:giờ|h)\s+{_P}\s+(?:hơn|gì\s+đó)\b",
    r"(?:^|\s)(?:hơn|gần|ngoài|quá|chừng\s+hơn)\s+\d{1,2}\s*(?:giờ|h(?![a-zà-ỹ])|g\b|:\d{2}|rưỡi)",
    r"\bkém\s+(?:0|[6-9]\d|\d{3,})\b",
    r"\bcanh\s+(?:\d|một|hai|ba|tư|năm)\b",
    r"\bgiờ\s+(?:tý|tí|sửu|dần|mão|mẹo|thìn|tỵ|tị|ngọ|mùi|thân|dậu|tuất|hợi)\b",
    r"\bnửa\s+đêm\s+về\s+sáng\b|\b12\s+giờ\s+đêm\s+về\s+sáng\b|\bkhuya\s+lơ\s+khuya\s+lắc\b",
]
_VAGUE_RE = [re.compile(p) for p in _VAGUE]


def _span_overnight(c, now, sub):
    """C16: a span whose end is earlier than its start crosses midnight when no day contradicts it."""
    from modules.agent.v9.temporal_ir import _span_parts
    if re.search(r"\d{4}-\d{2}-\d{2}", c):
        return None
    parts = _span_parts(c)
    if not parts:
        return None
    r = sub(c)
    m = re.fullmatch(r"-(\d+) phút", r or "")
    if not m or int(m.group(1)) >= 1440:
        return None
    lead = re.match(r"^(.*?)\b(?:từ)\s+", parts[0])
    a_txt = ((lead.group(1) + " ") if lead else "") + (parts[0][lead.end():] if lead else parts[0])
    b_txt = parts[1]

    def clear(txt):
        t = _TOK.search(txt)
        if not t:
            return None
        h = int(t.group(1))
        return "per" if re.search(rf"\b{_P}\b", txt) else "24" if (h >= 13 or h == 0 or re.match(r"0\d", t.group(1))) else None
    ka, kb = clear(a_txt), clear(b_txt)
    if ka is None or (kb is None and ka != "24"):
        return None
    a, b = _iso(sub(a_txt.strip())), _iso(sub(b_txt.strip()))
    if a is None or b is None:
        return None
    da, db = bool(_DAYW.search(a_txt)), bool(_DAYW.search(b_txt))
    if not db:
        b = datetime.combine(a.date(), b.timetz())
        while b < a:
            b += timedelta(days=1)
    elif not da:
        a = datetime.combine(b.date(), a.timetz())
        while a > b:
            a -= timedelta(days=1)
    n = int((b - a).total_seconds() // 60)
    return f"{n} phút" if 0 <= n < 1440 else None


_SOON = r"(?:lát\s+nữa|tí\s+nữa|chút\s+nữa|ít\s+nữa|chốc\s+nữa|lát\s+hồi|lát)"
_AGO = r"(?:hồi\s+nãy|lúc\s+nãy|vừa\s+nãy|ban\s+nãy|khi\s+nãy|khi\s+nãy)"
_HM = r"(\d{1,2})\s*(?:giờ|h)(?:\s*(\d{1,2})(?:\s*phút)?|\s*(rưỡi))?"


def compute(raw, now, sub):
    c = _canon(raw, now)
    if re.search(r"\d{4}-\d{2}-\d{2}", c):
        return None
    for rx in _VAGUE_RE:
        if rx.search(c):
            return ("none", None)
    if re.search(rf"(?<!lúc )\b\d{{1,2}}\s+tiếng\b(?:\s+(?:rưỡi|\d{{1,2}}(?:\s*phút)?))?\s+{_P}\b", c):
        return ("none", None)
    if _mismatch(c):
        return ("none", None)

    if re.search(rf"\b\d{{1,2}}\s*(?:giờ|h)\s+{_P}\s+\d{{1,2}}\b(?!\s*(?:tháng|/|phút|giờ|h\b|:|ngày|tuần|tiếng|năm|\.))", c):
        return ("none", None)

    if re.fullmatch(r"(?:sau|trong)\s+\d{1,2}\s*(?:giờ|h)(?:\s+(?:rưỡi|\d{1,2}(?:\s*phút)?))?", c):
        return ("none", None)

    m = re.fullmatch(r"sau\s+((?:\d+\s*tiếng(?:\s+rưỡi|\s+\d{1,2}\s*phút)?)|\d+\s*phút)", c)
    if m:
        from modules.agent.v9.temporal_ir import _minutes
        k = _minutes(m.group(1))
        if k is not None:
            return ("value", (now + timedelta(minutes=k)).isoformat())

    m = re.fullmatch(rf"({_SOON}|{_AGO})\s+(?:lúc\s+)?{_HM}|{_HM}\s+({_SOON}|{_AGO})", c)
    if m:
        g = m.groups()
        word, h, mi, half = (g[0], g[1], g[2], g[3]) if g[0] else (g[7], g[4], g[5], g[6])
        h, mi = int(h), (30 if half else int(mi or 0))
        if h > 23 or mi > 59:
            return ("none", None)
        hours = [h] if h >= 13 or h == 0 else [h % 12, h % 12 + 12]
        cands = [now.replace(hour=x, minute=mi, second=0, microsecond=0) for x in hours]
        past = bool(re.match(_AGO, word))
        pick = [x for x in cands if (x <= now if past else x > now)]
        if not pick:
            return ("none", None)
        return ("value", (max(pick) if past else min(pick)).isoformat())

    m = re.search(rf"\bhồi\s+{_PC}\b", c)
    if m and _TOK.search(c):
        rest = (c[:m.start()] + " " + m.group(1) + " " + c[m.end():]).strip()
        if _DAYW.search(rest) or _ARITH.search(rest):
            return None
        r = _iso(sub(re.sub(r"\s+", " ", rest)))
        if r is None:
            return ("none", None)
        if m.group(1) in ("tối", "đêm", "khuya"):
            for _ in range(2):
                if r > now:
                    r -= timedelta(days=1)
        if r > now:
            return ("none", None)
        return ("value", r.isoformat())

    m = re.fullmatch(rf"(?:lúc\s+)?{_HM}\s+(?:đêm|khuya)\s+nay|(?:đêm|khuya)\s+nay\s+(?:lúc\s+)?{_HM}", c)
    if m and now.hour < 5:
        h = int(m.group(1) or m.group(4))
        if h in (0, 12):
            return ("none", None)
        if 1 <= h <= 5:
            r = _iso(sub(c))
            return ("value", (r - timedelta(days=1)).isoformat()) if r else ("none", None)

    m = re.search(r"\b(\d{1,2})\s*(?:giờ|h)\s*kém\s*(\d{1,2})(?:\s*phút)?", c)
    if m and re.search(rf"\b{_P}\b", c) and not _ARITH.search(c):
        y = int(m.group(2))
        if not 1 <= y <= 59:
            return ("none", None)
        r = _iso(sub(_canon(c[:m.start()] + f"{m.group(1)} giờ" + c[m.end():], now)))
        if r is None:
            return ("none", None)
        return ("value", (r - timedelta(minutes=y)).isoformat())
    r = _span_overnight(c, now, sub)
    if r is not None:
        return ("value", r)
    return None


RULES = [
    ("C1", "từ chối", "giờ nằm ngoài khung của buổi đi kèm (sáng 0–11, trưa 10–16 / 1–4, chiều 1–9 / 12–18, "
     "tối 5–12 / 17–23, đêm 0–12 / 18–23, khuya 0–5 / 9–12 / 21–23); xét giờ được NÊU (trước 'kém')",
     "15 giờ sáng, 4 giờ tối, 5 giờ trưa, 11 giờ chiều, 0 giờ tối -> None"),
    ("C2", "từ chối", "'12 giờ sáng' (trưa hay nửa đêm?)", "12 giờ sáng mai -> None"),
    ("C3", "tính", "'X giờ kém Y <buổi>': buổi áp vào X rồi trừ Y phút; Y ngoài 1..59 -> None",
     "1 giờ kém 15 trưa -> 12:45 (trước: 00:45)"),
    ("C4", "từ chối", "phút / giờ mơ hồ: 'N giờ mấy / gì đó / hơn', 'N giờ kém' không số, 'hơn / gần / ngoài / quá N giờ', "
     "'N giờ chiều hơn', 'mấy giờ'", "3 giờ mấy chiều -> None (trước: 15:00)"),
    ("C5", "từ chối", "'N tiếng <buổi>' không có 'lúc': thời lượng hay giờ đồng hồ?", "7 tiếng tối nay -> None"),
    ("C6", "viết lại", "'lúc N tiếng' = 'lúc N giờ'", "vào lúc 8 tiếng rưỡi tối -> 20:30 (trước: 08:00)"),
    ("C7", "viết lại", "từ chỉ buổi ít gặp -> buổi chuẩn: chạng vạng / chập choạng / sẩm / xẩm / đầu hôm / tối mịt -> tối; "
     "hừng đông / rạng đông / bình minh / tờ mờ sáng / tinh mơ / tinh sương -> sáng; xế / quá / giữa / ban trưa, trưa trật, "
     "đứng bóng, giấc trưa -> trưa; nửa buổi sáng / chiều; ban sáng / chiều / tối / đêm",
     "6 giờ chạng vạng -> 18:00 (trước: 06:00)"),
    ("C8", "từ chối", "buổi theo canh / giờ can chi (khối 2 tiếng), 'nửa đêm về sáng'",
     "canh ba đêm nay -> None (trước: 03:00 mai)"),
    ("C9", "tính", "'hồi <buổi> <giờ>' (miền Nam: đã qua): sáng / trưa / chiều hôm nay và phải ≤ bây giờ; tối / đêm / "
     "khuya lùi về đêm gần nhất đã qua", "hồi khuya 1 giờ -> 18/11 01:00 (trước: 19/11 01:00)"),
    ("C10", "tính", "'lát nữa / tí nữa / chút nữa N giờ' = lần N giờ (sáng hoặc chiều) kế tiếp trong hôm nay; "
     "'hồi nãy / lúc nãy N giờ' = lần gần nhất đã qua; không có -> None", "lát nữa 3 giờ -> 15:00 (trước: 03:00)"),
    ("C11", "tính", "sau nửa đêm (trước 5 giờ): 'N giờ đêm / khuya nay' (1..5) là đêm đang ở; '12 giờ đêm nay' -> None",
     "2 giờ đêm nay lúc 01:00 -> 02:00 cùng ngày"),
    ("C12", "viết lại", "'H giờ <buổi> M phút / rưỡi' = 'H giờ M phút <buổi>'; số trơn sau buổi (phút hay ngày?) -> None",
     "3 giờ chiều 30 phút -> 15:30 (trước: 15:00)"),
    ("C13", "viết lại", "'7 g 30', '7g kém 15'", "7 g 30 -> 07:30 (trước: None)"),
    ("C14", "viết lại", "'N giờ rưỡi nữa', 'giờ rưỡi nữa', '± N giờ rưỡi' là thời lượng",
     "2 giờ rưỡi nữa -> bây giờ + 150 phút (trước: None)"),
    ("C15", "từ chối", "'sau / trong N giờ' trơn: sau N giờ đồng hồ hay N tiếng?", "sau 2 giờ -> None (trước: 02:00)"),
    ("C16", "tính", "khoảng qua nửa đêm: đầu cuối nhỏ hơn đầu đầu, hai đầu rõ sáng / chiều (có buổi hoặc giờ 24h) -> "
     "cuối sang ngày kế; ngày ghi ở một đầu áp cho đầu kia", "từ 9 giờ tối đến 2 giờ sáng -> 300 phút (trước: −420)"),
    ("C17", "viết lại", "'12 giờ M tối', '12 rưỡi tối', 'tối (nay) (lúc) 12 giờ' = sau nửa đêm (như N5)",
     "12 giờ 30 tối -> 00:30 hôm sau (trước: 12:30)"),
    ("C18", "viết lại", "'hồi hôm' (miền Nam) = đêm qua", "hồi hôm 9 giờ -> 21:00 hôm qua (trước: 09:00)"),
    ("C19", "tính", "'sau N tiếng (rưỡi / M phút)', 'sau N phút' = bây giờ + thời lượng", "sau 2 tiếng -> 12:00 (trước: None)"),
]
