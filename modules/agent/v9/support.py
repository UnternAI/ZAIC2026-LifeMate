from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import date, datetime

from .asr_post import itn
from .spoken import int_words
from .temporal_ir import resolve_ctx
from .textnorm import key as tone_key
from .textnorm import norm
from .timeutil import WEEKDAYS

__all__ = ["Conflict", "date_conflicts", "conflict_message", "NumberConflict", "number_conflicts", "number_message",
           "speech_lines", "relaxed_queries", "is_empty_result", "MAX_RELAXED"]

DATE_FORMATS = ("date", "date-time")
_ISO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")

_ISO_VALUE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")
_PUNCT = ".,;:!?…\"'()[]{}"


def speech_lines(text: str) -> dict[str, str]:
    """Các dòng nhận dạng của một lượt: {"main": …, "alt_whisper": …}; text thường (không có khối) -> {"main": text}."""
    text = text or ""
    if "<user_speech" not in text:
        return {"main": text.strip()}
    out = {}
    for raw in text.splitlines():
        m = re.match(r"\s*(main|alt\w*):\s?(.*)$", raw)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out or {"main": text.strip()}


_D2 = (r"(?:\d{1,2}|(?:hai|ba)\s+mươi(?:\s+(?:mốt|một|hai|ba|bốn|tư|lăm|năm|sáu|bảy|tám|chín))?"
       r"|mười(?:\s+(?:một|hai|ba|bốn|lăm|năm|sáu|bảy|tám|chín))?)")
_D = rf"(?:{_D2}|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín)"
_M = r"(?:\d{1,2}|mười\s+(?:một|hai)|mười|một|hai|ba|bốn|tư|năm|sáu|bảy|tám|chín)"
_MOD = r"(?:\s+(?:tuần\s+)?(?:này|sau|tới|trước)\b)?"
_PRE = r"(?:ngày|mùng|mồng)"

DAY_RE = re.compile(
    r"(?P<iso>\b\d{4}-\d{2}-\d{2}\b)"
    rf"|(?P<dmrel>\b{_PRE}\s+{_D}\s+tháng\s+(?:này|sau|tới)\b)"
    rf"|(?P<dm>\b(?:{_PRE}\s+)?(?:{_D}\s+tháng\s+{_M}\b|\d{{1,2}}/\d{{1,2}}(?:/\d{{4}})?\b))"
    rf"|(?P<d>\b(?:{_PRE}\s+{_D}|hôm\s+{_D2})\b(?!\s*(?:giờ|h\b|:|/|phút|tiếng|tháng|ngày|tuần|lần|bữa|buổi)))"
    rf"|(?P<wd>\bthứ\s+(?:hai|ba|tư|bốn|năm|sáu|bảy|[2-7])\b(?!\s+mươi){_MOD}|\bchủ\s+nhật\b{_MOD})"
    r"|(?P<rel>\bngày\s+(?:mai|mốt|kia)\b|\bngày\s+hôm\s+(?:nay|qua)\b|\b(?:hôm|bữa)\s+(?:nay|qua)\b"
    r"|\b(?:sáng|trưa|chiều|tối|đêm|khuya)\s+nay\b|(?<!mươi\s)\bmốt\b|\bmai\b(?!\s+(?:mốt|sau|này)\b))",
    re.I)

_KEY = {"wd": lambda d: d.weekday(), "d": lambda d: d.day, "dm": lambda d: (d.month, d.day)}
_STRICT = ["iso", "rel", "dmrel", "dm", "d", "wd"]

_N = (r"(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|vài|mấy|nửa)"
      r"(?:\s+(?:mươi|mốt|một|hai|ba|bốn|lăm|năm|sáu|bảy|tám|chín|rưỡi))*")
_CUE = rf"(?:thứ|chủ\s+nhật|mai|mốt|ngày|hôm|mùng|mồng|cuối|đầu|tuần|tháng|\d{{1,2}}(?:/|\s+tháng)|{_D}\s+tháng)\b"

REPEAT_RE = re.compile(
    r"\bmỗi\s+(?:ngày|tuần|tháng|năm|sáng|trưa|chiều|tối|đêm|thứ|chủ\s+nhật|buổi|lần|hôm|dịp)\b"
    r"|\b(?:hằng|hàng)\s+(?:ngày|tuần|tháng|năm|sáng|trưa|chiều|tối|đêm)\b|\bđịnh\s+kỳ\b|\blặp\s+lại\b|\bthường\s+xuyên\b"
    r"|\bcác\s+(?:ngày|thứ|buổi|tuần|hôm|tối|sáng)\b|\b(?:ngày|tuần|tháng)\s+nào\s+cũng\b"
    r"|\bcứ\s+(?:mỗi\s+)?(?:thứ|ngày|sáng|tối|tuần|chủ\s+nhật)\b"
    r"|\b(?:một|hai|ba|bốn|\d+)\s+lần\s+(?:một|mỗi|trên)\s+(?:ngày|tuần|tháng)\b"
    r"|\b(?:ngày|tuần|tháng)\s+(?:một|hai|ba|bốn|\d+)\s+lần\b", re.I)
RANGE_RE = re.compile(
    rf"\b(?:từ|kể\s+từ)\s+(?:sáng\s+|trưa\s+|chiều\s+|tối\s+)?{_CUE}"
    rf"|\b(?:đến|tới|cho\s+đến|cho\s+tới)\s+(?:hết\s+)?(?:sáng\s+|trưa\s+|chiều\s+|tối\s+)?{_CUE}"
    rf"|\bsuốt\b|\b(?:cả|nguyên|trong)\s+tuần\b|\btrong\s+{_N}\s+(?:ngày|tuần|tháng)\b|\bkéo\s+dài\b|\bliên\s+tục\b", re.I)
NIGHT_RE = re.compile(r"\b(?:đêm|khuya|rạng\s+sáng|không\s+giờ|0\s*(?:giờ|h))\b", re.I)
NOON12_RE = re.compile(r"\b(?:12|mười\s+hai)\s*(?:giờ|h)\b", re.I)
EVENT_RE = re.compile(r"\bcùng\s+(?:ngày|hôm)\b|\btrùng\s+(?:ngày|hôm|lịch)\b|\b(?:ngày|hôm)\s+diễn\s+ra\b"
                      r"|\b(?:trước|sau)\s+(?:buổi|cuộc|chuyến|lịch|sự\s+kiện|khi)\b", re.I)
LUNAR_RE = re.compile(r"\bâm\s+lịch\b|\brằm\b|\b(?:tháng|mùng|mồng)\s+\S+(?:\s+\S+)?\s+âm\b", re.I)

VAGUE_RE = re.compile(
    r"\b(?:hôm|bữa)\s+kia\b|\btuần\s+(?:này|sau|tới|trước|nữa|kế)\b|\btháng\s+(?:này|sau|tới|trước)\b"
    r"|\b(?:cuối|đầu|giữa)\s+(?:tuần|tháng|năm)\b|\bnăm\s+(?:sau|tới)\b|\btết\b|\bmai\b|(?<!mươi\s)\bmốt\b"
    r"|\b(?:hôm|ngày|bữa)\s+(?:khác|nào|đó|ấy|trước|sau|kế\s+tiếp|tiếp\s+theo|hôm\s+(?:đó|ấy|trước|sau))\b|\bthứ\s+\d",
    re.I)
OFFSET_RE = re.compile(
    rf"\b{_N}\s+(?:ngày|hôm|tuần|tháng|năm|tiếng|phút|giờ)\s+(?:nữa|sau|trước)\b"
    rf"|\b(?:trước|sau|sớm|muộn|trễ|lùi|dời|hoãn|cách|thêm)\s+(?:lại\s+|đó\s+|khoảng\s+)?{_N}\s+"
    r"(?:ngày|hôm|tuần|tháng|năm|tiếng|phút)\b", re.I)

NAME_BEFORE = {"anh", "chị", "em", "cô", "chú", "bác", "ông", "bà", "bạn", "cháu", "con", "bé", "thầy", "dì", "cậu", "mợ",
               "sếp", "mẹ", "má", "bố", "cha", "cho", "với", "gặp", "tên", "nhỏ", "thằng", "hoa", "cây", "cành", "chậu",
               "nàng", "chàng", "gái", "trai"}
ORDINAL_BEFORE = {"lần", "bài", "tập", "phần", "người", "số", "hàng", "tầng", "chương", "mục", "đứng", "đứa", "bản",
                  "trang", "ván", "hiệp", "câu", "ý", "hạng", "giải", "đợt", "kỳ", "khóa", "khoá", "lớp", "vòng", "bước",
                  "tuần", "tháng", "con", "cái", "cuốn", "quyển", "món", "căn", "phòng"}


@dataclass(frozen=True)
class Conflict:
    param: str
    sent: str
    phrase: str
    resolved: date

    @property
    def fixed(self) -> str:
        """Giá trị đã gửi với phần ngày thay bằng `resolved`; giờ, giây, múi giờ giữ nguyên."""
        return self.resolved.isoformat() + self.sent[10:]


def _date_of(s) -> date | None:
    if not isinstance(s, str) or not _ISO_DATE.match(s.strip()):
        return None
    try:
        return date.fromisoformat(s.strip()[:10])
    except ValueError:
        return None


def _night(line: str) -> bool:
    return bool(NIGHT_RE.search(line)) or (bool(NOON12_RE.search(line)) and not re.search(r"\btrưa\b", line, re.I))


def _line_refs(line: str, now: datetime) -> list[tuple[str, str, date]] | None:
    """[(cụm, loại, ngày)] của một dòng; None khi dòng mơ hồ (lặp, khoảng, đêm, mốc theo sự kiện, cụm không giải được…)."""
    if (REPEAT_RE.search(line) or RANGE_RE.search(line) or _night(line) or EVENT_RE.search(line)
            or LUNAR_RE.search(line)):
        return None
    refs, rest, pos = [], [], 0
    for m in DAY_RE.finditer(line):
        kind, phrase = m.lastgroup, m.group(0)
        before = line[:m.start()].split()
        prev = before[-1].strip(_PUNCT).lower() if before else ""
        if kind == "wd" and prev in ORDINAL_BEFORE:
            return None
        if kind == "rel" and phrase.lower() == "mai" and (prev in NAME_BEFORE or (m.start() > 0 and phrase[0].isupper())):
            return None
        expr = re.sub(r"thứ\s+([2-7])", lambda x: "thứ " + int_words(int(x.group(1))), phrase.lower())
        d = _date_of(resolve_ctx(expr, now))
        if d is None:
            return None
        refs.append((phrase, kind, d))
        rest += [line[pos:m.start()], " # "]
        pos = m.end()
    remainder = "".join(rest) + line[pos:]
    if VAGUE_RE.search(remainder) or OFFSET_RE.search(remainder):
        return None
    return refs


def _from_evidence(value: str, evidence: str) -> bool:
    """Giá trị có thể chép từ kết quả tool: đúng mốc YYYY-MM-DDTHH:MM, hoặc đúng chuỗi ngày "YYYY-MM-DD" (có ngoặc kép JSON)."""
    if not evidence:
        return False
    v = value.strip()
    if len(v) <= 10:
        return f'"{v[:10]}"' in evidence
    stamp = v[:16].replace(" ", "T")
    return stamp in evidence or stamp.replace("T", " ") in evidence


def _params(schema: dict) -> tuple[dict, set]:
    p = schema.get("parameters") if isinstance(schema.get("parameters"), dict) else schema
    return (p.get("properties") or {}), set(p.get("required") or [])


def date_conflicts(user_text: str, now: datetime, schema: dict, args: dict, *, evidence: str = "") -> list[Conflict]:

    if not isinstance(args, dict) or not isinstance(schema, dict) or schema.get("kind", "write") != "write":
        return []
    props, _ = _params(schema)
    cands = []
    for k, v in args.items():
        spec = props.get(k) or {}
        if not isinstance(v, str) or "enum" in spec or "x-ref" in spec:
            continue
        if spec.get("format") not in DATE_FORMATS and not (spec.get("format") is None and _ISO_VALUE.fullmatch(v.strip())):
            continue
        d = _date_of(v)
        if d is None:
            continue
        if _from_evidence(v, evidence):
            return []
        cands.append((k, v, d))
    if not cands or not user_text or now is None:
        return []
    per_line, phrase, kind = [], None, None
    for name, line in speech_lines(user_text).items():
        refs = _line_refs(line, now)
        if refs is None:
            return []
        if any(p.lower() == "mai" for p, _, _ in refs):
            arg_text = " ".join(str(v) for v in args.values() if isinstance(v, str))
            if re.search(r"\bMai\b", evidence or "") or re.search(r"\bmai\b", arg_text, re.I):
                return []
        per_line.append({d for _, _, d in refs})
        if name == "main" or phrase is None:
            phrase = refs[0][0] if refs else None
            kind = min((k for _, k, _ in refs), key=_STRICT.index) if refs else None
    if not per_line or len(per_line[0]) != 1 or any(s != per_line[0] for s in per_line):
        return []
    resolved = next(iter(per_line[0]))
    key = _KEY.get(kind, lambda d: d)
    if any(key(d) == key(resolved) for _, _, d in cands):
        return []
    return [Conflict(k, v, phrase, resolved) for k, v, _ in cands]


def conflict_message(conflicts: list[Conflict]) -> str:
    """Một câu trả lại cho model thay cho kết quả lệnh ghi, cùng dạng lỗi schema của harness ("CHƯA THỰC THI — …")."""
    if not conflicts:
        return ""
    c = conflicts[0]
    sent = ", ".join(f"{x.param} = {x.sent[:10]} ({WEEKDAYS[_date_of(x.sent).weekday()]})" for x in conflicts)
    return (f"CHƯA THỰC THI — sai ngày: {sent} nhưng người dùng nói \"{c.phrase}\" = {c.resolved.isoformat()} "
            f"({WEEKDAYS[c.resolved.weekday()]}). Sửa ngày theo BẢNG THỜI GIAN, giữ nguyên giờ, rồi gọi lại.")


NUM_SCALE = {"nghìn": 10**3, "ngàn": 10**3, "k": 10**3, "triệu": 10**6, "tr": 10**6, "tỷ": 10**9, "tỉ": 10**9,
             "trăm": 100, "chục": 10}
_NUMTOK = re.compile(r"\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d{1,2})?")
_NUM_EDGE = ",.;:!?…\"'()[]{}"

_NB = r"(?<![\d.,])"
_CLOCK_RE = re.compile(rf"{_NB}\b\d{{1,2}}\s*(?:giờ|h)(?:\s*\d{{1,2}}\b)?(?:\s*phút)?(?:\s+rưỡi)?"
                       rf"(?:\s+kém\s+\d{{1,2}}(?:\s*phút)?)?|{_NB}\b\d{{1,2}}:\d{{2}}\b", re.I)
_SPAN_RE = re.compile(rf"{_NB}\b\d+(?:[.,]\d+)?\s*(?:phút|giây|tiếng|ngày|tuần|tháng|năm|đêm|buổi)\b|\btháng\s+\d{{1,2}}\b"
                      rf"|\bnăm\s+\d{{4}}\b|{_NB}\b(?:19|20)\d{{2}}\b(?![.,]\d)|{_NB}\b0\d+\b(?![.,]\d)"
                      rf"|{_NB}\b\d{{8,}}\b", re.I)

NUM_AMBIG_RE = re.compile(
    r"\b(?:thêm|bớt|cộng|trừ|nhân|chia|gấp|tổng|mỗi|từng|còn\s+lại|chênh|đều|khoảng|tầm|cỡ|gần|hơn|ít\s+nhất|tối\s+đa"
    r"|tối\s+thiểu|không\s+quá|trở\s+lên|trở\s+xuống|dưới|phần\s+trăm|phẩy|chấm)\b|%|\bâm\s+\d", re.I)
_RELATIVE_RE = re.compile(r"\b(?:tăng|giảm|hạ|nâng)\b", re.I)
_ABSOLUTE_RE = re.compile(r"\b(?:lên|xuống|thành|về|mức)\b", re.I)


_LEFTOVER_RE = re.compile(r"\b(?:hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|mươi|trăm|chục|rưỡi|nửa|vài|mấy|tá)\b", re.I)
_YEAR_NAM_RE = re.compile(r"\b(?:cuối|đầu|giữa|hằng|hàng|mỗi|các|những|cả|trong|của|tết|mừng)\s+năm\b"
                          r"|\bnăm\s+(?:nay|ngoái|sau|tới|trước|học|mới|rồi|đó|ấy)\b", re.I)
_KIN_BA_RE = re.compile(r"\b(?:cho|với|của|gọi|nhắn|gửi|và|mẹ|má|ông|bà)\s+ba\b|\bba\s+(?:mẹ|má|ơi)\b", re.I)
UNIT_RATIOS = (100, 10**3, 10**6, 10**9)
NUM_WINDOW = (0.1, 10.0)


@dataclass(frozen=True)
class NumberConflict:
    param: str
    sent: float
    phrase: str
    stated: float


def _num_value(tok: str) -> float:
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", tok):
        return int(re.sub(r"[.,]", "", tok))
    return float(tok.replace(",", ".")) if re.search(r"[.,]", tok) else int(tok)


def _compose(parts: list[tuple[float, int | None, bool]]) -> float | None:
    """[(số, đơn vị, rưỡi)] -> giá trị; None khi mơ hồ ("1 triệu 2", "2 rưỡi", đơn vị không giảm dần)."""
    if len(parts) == 1:
        n, s, half = parts[0]
        if half and s is None:
            return None
        return n * (s or 1) + (s * 0.5 if half else 0)
    scales = [s for _, s, _ in parts]
    if None in scales or any(h for _, _, h in parts[:-1]) or any(a <= b for a, b in zip(scales, scales[1:])):
        return None
    return sum(n * s for n, s, _ in parts) + (scales[-1] * 0.5 if parts[-1][2] else 0)


def _line_number(line: str) -> tuple[str, float] | None:

    t = re.sub(r"(\d)(k|tr|đ|vnđ|vnd)\b", r"\1 \2", itn(line), flags=re.I)
    if NUM_AMBIG_RE.search(t) or (_RELATIVE_RE.search(t) and not _ABSOLUTE_RE.search(t)):
        return None
    for rx in (DAY_RE, _CLOCK_RE, _SPAN_RE, _YEAR_NAM_RE, _KIN_BA_RE):
        t = rx.sub(" § ", t)
    toks = [w.strip(_NUM_EDGE) for w in t.split()]
    found, rest, i = [], [], 0
    while i < len(toks):
        if not _NUMTOK.fullmatch(toks[i]):
            rest.append(toks[i])
            i += 1
            continue
        parts, j = [], i
        while j < len(toks) and _NUMTOK.fullmatch(toks[j]):
            n, s, half = _num_value(toks[j]), None, False
            j += 1
            if j < len(toks) and toks[j].lower() in NUM_SCALE:
                s, j = NUM_SCALE[toks[j].lower()], j + 1
            if j < len(toks) and toks[j].lower() == "rưỡi":
                half, j = True, j + 1
            parts.append((n, s, half))
            if s is None:
                break
        found.append((" ".join(toks[i:j]), _compose(parts)))
        i = j
    if len(found) != 1 or found[0][1] is None or _LEFTOVER_RE.search(" ".join(rest)):
        return None
    return found[0]


def _num_in_evidence(v: float, evidence: str) -> bool:
    if not evidence:
        return False
    forms = {f"{v:g}"} if v != int(v) else {str(int(v)), f"{int(v):,}", f"{int(v):,}".replace(",", ".")}
    return any(re.search(rf"(?<![\d.,]){re.escape(f)}(?![\d])", evidence) for f in forms)


def _is_number_spec(spec) -> bool:
    t = spec.get("type") if isinstance(spec, dict) else None
    types = t if isinstance(t, list) else [t]
    return any(x in ("integer", "number") for x in types)


def number_conflicts(user_text: str, schema: dict, args: dict, *, evidence: str = "") -> list[NumberConflict]:

    if not isinstance(args, dict) or not isinstance(schema, dict) or schema.get("kind", "write") != "write" or not user_text:
        return []
    props, _ = _params(schema)
    nums = [k for k in args if _is_number_spec(props.get(k))]
    if len(nums) != 1:
        return []
    k = nums[0]
    v = args[k]
    if "enum" in props[k] or isinstance(v, bool) or not isinstance(v, (int, float)):
        return []
    got = [_line_number(line) for line in speech_lines(user_text).values()]
    if not got or any(g is None for g in got) or len({g[1] for g in got}) != 1:
        return []
    phrase, stated = got[0]
    if stated <= 0 or v <= 0 or math.isclose(v, stated) or _num_in_evidence(v, evidence):
        return []
    r = v / stated
    if any(math.isclose(r, f) or math.isclose(r, 1 / f) for f in UNIT_RATIOS):
        return []
    if not NUM_WINDOW[0] - 1e-9 <= r <= NUM_WINDOW[1] + 1e-9:
        return []
    return [NumberConflict(k, v, phrase, int(stated) if stated == int(stated) else stated)]


def number_message(conflicts: list[NumberConflict]) -> str:
    """Một câu trả lại cho model thay cho kết quả lệnh ghi, cùng dạng "CHƯA THỰC THI — …"."""
    if not conflicts:
        return ""
    c = conflicts[0]
    fmt = lambda x: f"{x:g}" if x != int(x) else str(int(x))
    return (f"CHƯA THỰC THI — sai số: {c.param} = {fmt(c.sent)} nhưng người dùng nói \"{c.phrase}\" = {fmt(c.stated)}. "
            "Sửa giá trị theo lời người dùng rồi gọi lại.")


MAX_RELAXED = 3
_KIN = re.compile(r"^(?:(?:anh|chị|em|cô|chú|bác|ông|bà|sếp|thầy|dì|cậu|mợ|bé|con|cháu|bạn)\s+)+", re.I)


def is_empty_result(result) -> bool:

    if isinstance(result, str):
        try:
            result = json.loads(result)
        except ValueError:
            return False
    if isinstance(result, list):
        return not result
    if not isinstance(result, dict) or result.get("ok") is False or result.get("error"):
        return False
    for v in result.values():
        if isinstance(v, list):
            return not v
    return False


def _free_text(spec) -> bool:
    """Chữ tự do theo schema: type string, không enum, không format, không x-ref."""
    return isinstance(spec, dict) and spec.get("type") == "string" and not any(k in spec for k in ("enum", "format", "x-ref"))


def _texty(v) -> bool:
    """Có ít nhất một từ toàn chữ cái (loại mã, số điện thoại, ID không có x-ref)."""
    return isinstance(v, str) and any(t.strip(_PUNCT).isalpha() for t in v.split())


def _shorten(v: str) -> str | None:
    """Cụm viết hoa (tên riêng) dài nhất; không có thì bỏ từ xưng hô đầu ("anh tuấn" -> "tuấn"); không thì 2 từ cuối."""
    toks = v.split()
    if len(toks) < 2:
        return None
    runs, cur = [], []
    for i, t in enumerate(toks):
        w = t.strip(_PUNCT)
        if w[:1].isupper() or (cur and w.isdigit()):
            cur.append(i)
        elif cur:
            runs, cur = runs + [cur], []
    if cur:
        runs.append(cur)
    runs = [r for r in runs if not (r[0] == 0 and len(r) == 1)]
    if runs:
        best = max(reversed(runs), key=len)
        cand = " ".join(toks[best[0]:best[-1] + 1]).strip(_PUNCT)
        if cand and cand != v.strip():
            return cand
    stripped = _KIN.sub("", v.strip()).strip()
    if stripped and stripped != v.strip():
        return stripped
    return " ".join(toks[-2:]) if len(toks) > 2 else None


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


def _lev(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _case_like(src: str, win: list[str]) -> str:
    st = [t for t in src.split() if t[:1].isalpha()]
    cap = lambda w: w[:1].upper() + w[1:]
    if st and all(t[:1].isupper() for t in st):
        return " ".join(cap(w) for w in win)
    if len(src.split()) == len(win):
        return " ".join(cap(w) if s[:1].isupper() else w for s, w in zip(src.split(), win))
    return " ".join(win)


def _alt_span(v: str, alt: str, max_dist: float = 0.4) -> str | None:
    """Đoạn của dòng ASR phụ ứng với giá trị v (cửa sổ gần nhất theo chữ bỏ dấu); None nếu dòng phụ đã có đúng v
    (không có gì mới) hoặc không có đoạn nào đủ gần."""
    q = norm(v)
    words = [t.strip(_PUNCT) for t in alt.split()]
    words = [w for w in words if w]
    if not q or not words:
        return None
    qk, qt = _fold(" ".join(q)), [tone_key(t) for t in q]
    at = [tone_key(t) for t in norm(" ".join(words))]
    if any(at[i:i + len(qt)] == qt for i in range(len(at) - len(qt) + 1)):
        return None
    n, best = len(v.split()), None
    for size in sorted({max(1, n - 1), n, n + 1}):
        for i in range(len(words) - size + 1):
            win = words[i:i + size]
            wk = _fold(" ".join(norm(" ".join(win))))
            score = (_lev(qk, wk) / max(len(qk), len(wk), 1), abs(size - n), i)
            if best is None or score < best[0]:
                best = (score, win)
    if best is None or best[0][0] > max_dist:
        return None
    return _case_like(v, best[1])


def relaxed_queries(schema: dict, args: dict, alt_text: str | None = None) -> list[dict]:

    if not isinstance(args, dict) or not args or not isinstance(schema, dict):
        return []
    props, required = _params(schema)
    order = [k for k in props if k in args]
    free = [k for k in order if _free_text(props[k]) and _texty(args[k])]
    filters = [k for k in order if k not in required and not _free_text(props[k])]
    out: list[dict] = []

    def add(c: dict) -> None:
        if c != args and c not in out:
            out.append(c)

    for k in filters:
        add({x: v for x, v in args.items() if x != k})
    if len(filters) > 1:
        add({x: v for x, v in args.items() if x not in filters})
    for k in free:
        s = _shorten(args[k])
        if s:
            add({**args, k: s})
    if alt_text and "<user_speech" in alt_text:
        alt_text = next((v for k, v in speech_lines(alt_text).items() if k != "main"), None)
    if alt_text:
        for k in free:
            s = _alt_span(args[k], alt_text)
            if s and s != args[k]:
                add({**args, k: s})
    return out[:MAX_RELAXED]
