from __future__ import annotations

import re
import unicodedata

DIGIT = {"không": 0, "một": 1, "hai": 2, "ba": 3, "bốn": 4, "năm": 5, "sáu": 6, "bảy": 7, "tám": 8, "chín": 9}
UNIT_ALIASES = {"mốt": 1, "lăm": 5, "tư": 4}
NUMWORDS = set(DIGIT) | set(UNIT_ALIASES) | {"mười", "mươi", "trăm", "lẻ", "linh"}
SCALES = {"nghìn", "ngàn", "triệu", "tỷ", "tỉ"}

STRONG_AFTER = SCALES | {"giờ", "phút", "giây", "đồng", "tuổi", "độ", "ký", "kg", "kí", "lít", "km", "mét", "phần", "%",
                         "suất", "ngày", "tuần", "tháng", "tiếng"}
STRONG_BEFORE = {"tháng", "ngày", "số", "tầng", "kênh", "giờ", "lúc", "khoảng", "tới", "đến", "còn", "dưới", "trên", "quá",
                 "vượt", "tối đa", "tối thiểu"}
NEVER_BEFORE = {"thứ"}
NOT_UNIT_AFTER = {"chút", "lát", "mình", "nào", "ai", "khi", "lúc", "nay", "ngoái", "sau", "trước", "tới", "kia", "cái"}
PUNCT = ".,;:!?…\"'()[]"


def _parse_sub1000(toks: list[str]) -> int | None:
    """Số 0..999 đọc bằng chữ (đã chuẩn: không có từ scale) -> int, None nếu không hợp lệ."""
    if not toks:
        return None
    i, val = 0, 0
    if len(toks) >= 2 and toks[1] == "trăm" and toks[0] in DIGIT:
        val, i = DIGIT[toks[0]] * 100, 2
        if i == len(toks):
            return val
    rest = toks[i:]
    if rest[0] in ("lẻ", "linh"):
        if len(rest) == 2 and rest[1] in DIGIT and DIGIT[rest[1]] > 0 and i:
            return val + DIGIT[rest[1]]
        return None
    if rest[0] == "mười":
        if len(rest) == 1:
            return val + 10
        if len(rest) == 2 and (rest[1] in DIGIT or rest[1] == "lăm") and rest[1] != "không":
            return val + 10 + (5 if rest[1] == "lăm" else DIGIT[rest[1]])
        return None
    if rest[0] in DIGIT:
        d = DIGIT[rest[0]]
        if len(rest) == 1:
            return None if i else d
        if rest[1] == "mươi" and d >= 2:
            if len(rest) == 2:
                return val + d * 10
            if len(rest) == 3:
                u = rest[2]
                if u in UNIT_ALIASES:
                    return val + d * 10 + UNIT_ALIASES[u]
                if u in DIGIT and u != "không":
                    return val + d * 10 + DIGIT[u]
            return None
        if len(rest) == 2 and d >= 2 and rest[1] in UNIT_ALIASES and not i:
            return d * 10 + UNIT_ALIASES[rest[1]]
    return None


def _longest_number(words: list[str], start: int) -> tuple[int, int] | None:
    """Tìm cụm số dài nhất (0..999) bắt đầu tại start -> (giá trị, số token)."""
    best = None
    for end in range(start + 1, min(start + 6, len(words)) + 1):
        if words[end - 1] not in NUMWORDS:
            break
        v = _parse_sub1000(words[start:end])
        if v is not None:
            best = (v, end - start)
    return best


def _split_punct(tok: str) -> tuple[str, str, str]:
    a = len(tok) - len(tok.lstrip(PUNCT))
    b = len(tok.rstrip(PUNCT))
    return tok[:a], tok[a:b], tok[b:]


def itn(text: str) -> str:
    raw = text.split()
    parts = [_split_punct(t) for t in raw]
    words = [unicodedata.normalize("NFC", p[1]).lower() for p in parts]
    out, i = [], 0
    while i < len(words):
        w = words[i]

        j = i
        while j < len(words) and words[j] in DIGIT and parts[j][2] == "":
            j += 1
        if j - i >= 8 or (j < len(words) and words[j] in DIGIT and j + 1 - i >= 8):
            j = j + 1 if j < len(words) and words[j] in DIGIT else j
            out.append(parts[i][0] + "".join(str(DIGIT[x]) for x in words[i:j]) + parts[j - 1][2])
            i = j
            continue
        prev = words[i - 1] if i else ""
        prev2 = " ".join(words[max(0, i - 2):i])
        if w in ("tư",) and prev == "tháng":
            out.append(parts[i][0] + "4" + parts[i][2])
            i += 1
            continue
        num = _longest_number(words, i) if w in NUMWORDS and prev not in NEVER_BEFORE else None
        if num:
            val, n = num
            nxt = words[i + n] if i + n < len(words) else ""
            strong = (nxt in STRONG_AFTER and nxt not in NOT_UNIT_AFTER) or prev in STRONG_BEFORE or prev2 in STRONG_BEFORE
            if nxt == "phần" and (words[i + n + 1] if i + n + 1 < len(words) else "") != "trăm":
                strong = prev in STRONG_BEFORE
            if (n >= 2 or strong) and not (n == 1 and w == "một" and not strong):
                if nxt not in NOT_UNIT_AFTER or n >= 2:
                    out.append(parts[i][0] + str(val) + parts[i + n - 1][2])
                    i += n
                    continue
        out.append(raw[i])
        i += 1
    return " ".join(out)


VARIANT_MAP = {"dùm": "giùm", "ngàn": "nghìn", "tỉ": "tỷ"}


def normalize_variants(text: str, enabled: bool = True) -> str:
    if not enabled:
        return text
    out = []
    for t in text.split():
        a, core, b = _split_punct(t)
        low = core.lower()
        rep = VARIANT_MAP.get(low)
        out.append(a + (rep if rep and core == low else core) + b)
    return " ".join(out)


ENTITY_KEYS = {"name", "title", "location", "label", "address", "channel", "program", "station", "show", "artist", "track",
               "playlist", "place", "destination", "pickup", "dropoff", "restaurant", "merchant", "contact_name", "room",
               "device", "beneficiary", "account_name", "provider", "store", "course", "book", "author", "team"}
HONORIFICS = {"anh", "chị", "em", "cô", "chú", "bác", "ông", "bà", "sếp", "bạn", "con", "cháu", "dì", "cậu", "mợ", "thím"}


PROTECTED_CONTEXT = NUMWORDS | SCALES | set((
    "không chưa đừng chẳng chả khỏi thôi hông hổng "
    "mai mốt nay qua kia sáng trưa chiều tối đêm tuần tháng thứ chủ nhật giờ phút giây ngày hôm "
    "đặt dời hủy huỷ nhắc nhắn gọi gửi chuyển bật tắt mở đóng tạo xóa xoá thêm trả nạp đổi ghi lưu phát dừng "
    "tìm báo đọc hẹn đăng ký mua thanh toán giảm tăng chỉnh kiểm tra rút đón hoãn lùi"
).split())


def fold(s: str) -> str:
    t = unicodedata.normalize("NFD", s.lower()).replace("đ", "d").replace("Đ", "d")
    return "".join(c for c in t if not unicodedata.combining(c))


def _syllables(s: str) -> list[str]:
    return re.findall(r"[^\W\d_]+", unicodedata.normalize("NFC", s))


def _walk(obj, key=None):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(v, k)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk(v, key)
    elif isinstance(obj, str) and key in ENTITY_KEYS:
        yield obj


def context_entities(item: dict) -> list[str]:
    """Cụm thực thể ≥ 2 âm tiết lấy từ input của mẫu (không đọc state, không dùng dữ liệu mẫu khác)."""
    ents = []
    prof = (item.get("context") or {}).get("user_profile") or {}
    for k in ("name", "home_address", "work_address", "city"):
        v = prof.get(k)
        if isinstance(v, str):
            ents += [p.strip() for p in v.split(",")]
    for h in item.get("history") or []:
        if h.get("role") != "assistant":
            continue
        ents += list(_walk(h.get("tool_results") or []))
        for c in h.get("tool_calls") or []:
            ents += list(_walk(c.get("arguments") or {}))

        for sent in re.split(r"[.!?…\n]+", unicodedata.normalize("NFC", h.get("text") or "")):
            toks = re.findall(r"[^\W\d_]+|[^\w\s]", sent)
            run = []
            for i, t in enumerate(toks + ["."]):
                if i > 0 and t[:1].isalpha() and t[0].isupper():
                    run.append(t)
                    continue
                if len(run) >= 2:
                    ents.append(" ".join(run))
                run = []
    out, seen = [], set()
    for e in ents:
        syl = _syllables(e)
        if not syl:
            continue
        if syl[0].lower() in HONORIFICS and len(syl) >= 3:
            cand = [" ".join(syl), " ".join(syl[1:])]
        else:
            cand = [" ".join(syl)]
        for c in cand:
            if len(_syllables(c)) >= 2 and len(c) <= 60 and fold(c) not in seen:
                seen.add(fold(c))
                out.append(c)
    return out


def _lev(a: str, b: str) -> int:
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
    return d[-1]


def _close(window: list[str], cand: list[str]) -> bool:
    for source, target in zip(window, cand):
        a, b = source.lower(), target.lower()
        if a != b and (a in PROTECTED_CONTEXT or b in PROTECTED_CONTEXT or
                       any(c.isdigit() for c in a + b)):
            return False
    fw, fc = [fold(x) for x in window], [fold(x) for x in cand]
    if [x.lower() for x in window] == [x.lower() for x in cand]:
        return False
    if fw == fc:
        return True
    same = sum(a == b for a, b in zip(fw, fc))
    if same * 2 < len(fc):
        return False

    return all(_lev(a, b) <= 1 and abs(len(a) - len(b)) <= 1 and (a == b or len(b) >= 3) for a, b in zip(fw, fc))


def context_fix(text: str, item: dict) -> tuple[str, list[tuple[str, str]]]:
    ents = sorted(context_entities(item), key=lambda e: -len(_syllables(e)))
    toks = text.split()
    cores = [_split_punct(t) for t in toks]
    words = [c[1] for c in cores]
    used = [False] * len(words)
    repl: list[tuple[int, int, str]] = []
    for e in ents:
        cs = _syllables(e)
        k = len(cs)
        for s in range(0, len(words) - k + 1):
            if any(used[s:s + k]) or not all(words[s:s + k]):
                continue
            if _close(words[s:s + k], cs):
                repl.append((s, k, " ".join(cs)))
                for t in range(s, s + k):
                    used[t] = True
    if not repl:
        return text, []
    log, out, i = [], [], 0
    starts = {s: (k, e) for s, k, e in repl}
    while i < len(words):
        if i in starts:
            k, e = starts[i]
            log.append((" ".join(words[i:i + k]), e))
            out.append(cores[i][0] + e + cores[i + k - 1][2])
            i += k
        else:
            out.append(toks[i])
            i += 1
    return " ".join(out), log


_VI_SYL = re.compile(r"(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?[aeiouy]{1,3}(ch|ng|nh|[cmnpt])?")
_VI_MARK = re.compile(r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]")

_NUM_MODIFIER = {"phần", "%", "nghìn", "ngàn", "triệu", "tỷ", "tỉ", "k", "đồng", "rưỡi", "giờ", "phút", "giây", "tiếng",
                 "ngày", "tuần", "tháng", "năm", "tuổi", "lần", "cái", "chiếc", "người", "độ", "km", "mét", "m", "kg",
                 "lít", "ly", "suất", "phần trăm", "x"}


def join_codes(text: str) -> str:

    toks = text.split()
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        after = toks[i + 2].lower() if i + 2 < len(toks) else ""
        if (nxt.isdigit() and t.isascii() and t.isalpha() and 1 <= len(t) <= 4
                and not re.search(r"[aeiouy]", t.lower()) and after not in _NUM_MODIFIER):
            out.append(t.upper() + nxt)
            i += 2
            continue
        out.append(t)
        i += 1
    return " ".join(out)


_LAM_UNITS = ("phút|giây|giờ|tiếng|nghìn|ngàn|triệu|tỷ|tỉ|độ|người|phần|ngày|tuần|tuổi|km|ki lô mét|mét|ký|kí|kg|lít|cái|chiếc|"
              "vé|suất|đêm|lần|đồng|k|củ|ly|cốc|hộp|gói|chai|phòng|bàn|trang|số")
_LAM_UNIT_RE = re.compile(rf"\b(mười|mươi)\s+năm(?=\s+(?:{_LAM_UNITS})\b)", re.IGNORECASE)
_LAM_CLOCK_RE = re.compile(r"(\bgiờ\s+(?:kém\s+)?(?:(?:một|hai|ba|bốn|năm)\s+)?)(mười|mươi)\s+năm\b", re.IGNORECASE)


def lam_fix(text: str) -> str:
    text = _LAM_UNIT_RE.sub(lambda m: f"{m.group(1)} lăm", text)
    return _LAM_CLOCK_RE.sub(lambda m: f"{m.group(1)}{m.group(2)} lăm", text)


def kem_fix(text: str) -> str:
    from .spoken import int_words
    toks = text.split(" ")
    low = [re.sub(r"[^\w]", "", t.lower()) for t in toks]
    out, i = [], 0
    while i < len(toks):
        done = False
        if low[i] == "giờ" and i + 1 < len(low) and low[i + 1] == "kém" and out:

            for nx in (2, 1):
                if len(out) < nx:
                    continue
                xw = [re.sub(r"[^\w]", "", t.lower()) for t in out[-nx:]]
                x = _parse_sub1000(xw)
                if x is None or not 1 <= x <= 24:
                    continue
                for ny in (3, 2, 1):
                    yw = low[i + 2:i + 2 + ny]
                    if len(yw) < ny:
                        continue
                    y = _parse_sub1000(yw)
                    if y is None or not 1 <= y <= 59:
                        continue
                    h = x - 1 if x > 1 else 12
                    tail = re.search(r"[^\w]*$", toks[i + 1 + ny]).group(0)
                    out = out[:-nx] + [int_words(h), "giờ", int_words(60 - y) + tail]
                    i += 2 + ny
                    done = True
                    break
                if done:
                    break
        if not done:
            out.append(toks[i])
            i += 1
    return " ".join(out)


_EMAIL_STOP = {"là", "gửi", "cho", "tới", "đến", "email", "mail", "thư", "chỉ", "ghi", "sang", "vào", "về", "của", "qua", "bằng",
               "mới", "thành", "đổi", "địa", "nhé", "nha", "với", "và", "rồi", "theo", "tên"}
_DIGW = {"không": 0, "một": 1, "mốt": 1, "hai": 2, "ba": 3, "bốn": 4, "tư": 4, "năm": 5, "lăm": 5, "sáu": 6, "bảy": 7, "tám": 8,
         "chín": 9}


def _ascii(w: str) -> str:
    w = unicodedata.normalize("NFD", w.replace("đ", "d").replace("Đ", "D"))
    return "".join(ch for ch in w if unicodedata.category(ch) != "Mn").lower()


def _num_run(ws: list[str]) -> str:

    if any(w in ("mươi", "mười", "trăm", "linh", "lẻ") for w in ws):
        v = _parse_sub1000(ws)
        if v is not None:
            return str(v)
    if len(ws) == 2 and ws[1] in ("mốt", "lăm", "tư") and _DIGW.get(ws[0], 0) >= 2:
        return str(_DIGW[ws[0]] * 10 + _DIGW[ws[1]])
    return "".join(str(_DIGW[w]) for w in ws if w in _DIGW)


def _email_part(toks: list[str]) -> str:
    out, i = [], 0
    while i < len(toks):
        w = toks[i]
        if w == "chấm":
            out.append(".")
        elif w == "gạch" and i + 1 < len(toks) and toks[i + 1] in ("dưới", "chân"):
            out.append("_")
            i += 1
        elif w == "gạch":
            out.append("-")
            i += 1 if i + 1 < len(toks) and toks[i + 1] == "ngang" else 0
        elif w in _DIGW or w in ("mươi", "mười", "trăm", "linh", "lẻ"):
            j = i
            while j < len(toks) and (toks[j] in _DIGW or toks[j] in ("mươi", "mười", "trăm", "linh", "lẻ")):
                j += 1
            out.append(_num_run(toks[i:j]))
            i = j - 1
        else:
            out.append(_ascii(w))
        i += 1
    return "".join(out)


def email_fix(text: str) -> str:
    toks = text.split(" ")
    low = [re.sub(r"[^\w]", "", t.lower()) for t in toks]
    for k in range(len(low) - 1):
        if not (low[k] == "a" and low[k + 1] == "còng"):
            continue

        s = k
        while s > 0 and k - s < 6 and low[s - 1]:

            if low[s - 1] in _EMAIL_STOP and not (s >= 2 and low[s - 2] == "chấm"):
                break

            if re.search(r"[,.;:!?]$", toks[s - 1]) and s - 1 != k - 1:
                break
            s -= 1

        e = k + 2
        if e >= len(low) or not low[e] or low[e] in _EMAIL_STOP:
            continue
        j = e + 1
        while j + 1 < len(low) and low[j] == "chấm" and low[j + 1] and low[j + 1] not in _EMAIL_STOP:
            j += 2
        if s == k or j == e + 1:
            continue
        local, domain = _email_part(low[s:k]), _email_part(low[e:j])
        if not local or "." not in domain:
            continue
        tail = re.search(r"[^\w]*$", toks[j - 1]).group(0)
        return email_fix(" ".join(toks[:s] + [f"{local}@{domain}{tail}"] + toks[j:]))
    return text


def post(text: str, item: dict | None = None, steps: tuple[str, ...] = ("itn", "variants", "context")) -> str:
    return post_with_log(text, item, steps)[0]


def post_with_log(text: str, item: dict | None = None, steps: tuple[str, ...] = ("itn", "variants", "context")):
    if "\n" in text:
        out, log = [], []
        for line in text.split("\n"):
            t, l = post_with_log(line, item, steps)
            out.append(t)
            log += l
        return "\n".join(out), log
    log = []
    for st in steps:
        if st == "variants":
            text = normalize_variants(text)
        elif st == "context" and item is not None:
            text, l = context_fix(text, item)
            log += l
        elif st == "itn":
            text = itn(text)
        elif st == "codes":
            text = join_codes(text)
        elif st == "lam":
            text = lam_fix(text)
        elif st == "email":
            text = email_fix(text)
        elif st == "kem":
            text = kem_fix(text)
    return text, log
