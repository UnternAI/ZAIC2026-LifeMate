from __future__ import annotations

import re
import unicodedata

DIG = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]


def _unit_after_tens(u: int) -> str:
    return {1: "mốt", 4: "tư", 5: "lăm"}.get(u, DIG[u])


def _two(n: int, short: bool = False) -> list[str]:
    t, u = divmod(n, 10)
    if t == 0:
        return [DIG[u]]
    if t == 1:
        return ["mười"] + (["lăm" if u == 5 else DIG[u]] if u else [])
    if short and u:
        return [DIG[t], "lăm" if u == 5 else DIG[u]]
    return [DIG[t], "mươi"] + ([_unit_after_tens(u)] if u else [])


def _three(n: int, full: bool) -> list[str]:
    h, rest = divmod(n, 100)
    w = []
    if h or full:
        w += [DIG[h], "trăm"]
    if rest == 0:
        return w
    if rest < 10 and (h or full):
        return w + ["linh", DIG[rest]]
    return w + _two(rest)


def int_words(n: int) -> str:
    if n == 0:
        return "không"
    units = ["", "nghìn", "triệu", "tỷ"]
    groups = []
    while n:
        groups.append(n % 1000)
        n //= 1000
    words = []
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        words += _three(g, full=i < len(groups) - 1) + ([units[i]] if i else [])
    return " ".join(words)


def digits_words(s: str) -> str:
    return " ".join(DIG[int(c)] for c in s)


def _number(raw: str) -> str:
    raw_digits = re.sub(r"\D", "", raw)
    if not raw_digits:
        return raw
    if raw_digits.startswith("0") and len(raw_digits) > 1:
        return digits_words(raw_digits)
    if len(raw_digits) > 12:
        return digits_words(raw_digits)
    return int_words(int(raw_digits))


def _code(m: re.Match) -> str:
    letters, num = m.group(1), m.group(2)
    if len(num) <= 2:
        spoken = " ".join(_two(int(num), short=True))
    else:
        spoken = digits_words(num)
    return f" {letters} {spoken} "


def to_spoken(text: str) -> str:
    s = unicodedata.normalize("NFC", str(text or "")).lower()
    s = s.replace("@", " a còng ")
    s = re.sub(r"(\d{1,2})\s*h\b", lambda m: f" {int_words(int(m.group(1)))} giờ ", s)
    s = re.sub(r"(\d{1,2})[:h](\d{2})\b", lambda m: f" {int_words(int(m.group(1)))} giờ "
               + ("" if m.group(2) == "00" else int_words(int(m.group(2))) + " "), s)
    s = re.sub(r"(\d)\s*%", r"\1 phần trăm", s)
    s = re.sub(r"\b([a-zà-ỹđ]+)(\d+)\b", _code, s)
    s = re.sub(r"\b0\d(?:[\d.\s-]*\d){6,}\b", lambda m: " " + digits_words(re.sub(r"\D", "", m.group(0))) + " ", s)
    s = re.sub(r"\b(\d+)[.,](\d{1,2})\b(?![.,]?\d)", lambda m: f" {int_words(int(m.group(1)))} phẩy {digits_words(m.group(2))} ", s)
    s = re.sub(r"\d[\d.,]*\d|\d", lambda m: " " + _number(m.group(0)) + " ", s)
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s)
    return " ".join(s.split())
