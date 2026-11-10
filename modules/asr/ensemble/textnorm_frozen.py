from __future__ import annotations

import re
import unicodedata

DIG = ["không", "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín"]
UNITS = ["", "nghìn", "triệu", "tỷ"]
TONES = {"̀": "2", "́": "1", "̉": "3", "̃": "4", "̣": "5"}
VARIANTS = [(r"\blinh\b", "lẻ"), (r"\bngàn\b", "nghìn"), (r"\btỉ\b", "tỷ"), (r"\bmươi mốt\b", "mươi một"),
            (r"\bmươi lăm\b", "mươi năm"), (r"\bmười lăm\b", "mười năm"), (r"\bmươi tư\b", "mươi bốn")]
LENIENT = {"hông": "không", "hổng": "không", "hem": "không", "tui": "tôi", "dùm": "giùm", "nghen": "nha", "nhen": "nha",
           "nhé": "nha", "nghe": "nha", "hen": "nha", "ni": "này", "nớ": "đó", "mô": "nào", "răng": "sao", "rứa": "vậy",
           "vầy": "vậy", "dzậy": "vậy", "ổng": "ông", "bả": "bà", "ạ": "à", "ừ": "ờ", "ừm": "ờ", "ưm": "ờ",
           "chấm": "phẩy", "ngàn": "nghìn", "linh": "lẻ"}


def _three(n: int, full: bool) -> list[str]:
    h, t, u = n // 100, (n // 10) % 10, n % 10
    w = []
    if h or full:
        w += [DIG[h], "trăm"]
    if t == 0:
        if u and (h or full):
            w.append("lẻ")
        if u:
            w.append(DIG[u])
    elif t == 1:
        w.append("mười")
        if u:
            w.append(DIG[u])
    else:
        w += [DIG[t], "mươi"]
        if u:
            w.append(DIG[u])
    return w


def int_words(n: int) -> str:
    if n == 0:
        return "không"
    groups = []
    while n:
        groups.append(n % 1000)
        n //= 1000
    words = []
    for i in range(len(groups) - 1, -1, -1):
        g = groups[i]
        if g == 0:
            continue
        words += _three(g, full=i < len(groups) - 1) + ([UNITS[i % 3]] if i % 3 else []) + (["tỷ"] * (i // 3))
    return " ".join(w for w in words if w)


def _num(m: re.Match) -> str:
    raw = m.group(0).replace(".", "").replace(",", "")
    if re.fullmatch(r"0\d+", raw):
        return " " + " ".join(DIG[int(c)] for c in raw) + " "
    try:
        return " " + int_words(int(raw)) + " "
    except ValueError:
        return " " + m.group(0) + " "


def norm(text: str) -> list[str]:
    s = unicodedata.normalize("NFC", str(text or "")).lower()

    s = re.sub(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b",
               lambda m: f"{m.group(1)} tháng {m.group(2)}" + (f" năm {m.group(3)}" if m.group(3) else ""), s)

    s = re.sub(r"\b(\d+)\.(\d{1,2})\b(?![.,]?\d)", r"\1 phẩy \2", s)
    s = re.sub(r"(\d)\s*(?:đ|vnđ|vnd)\b", r"\1 đồng", s)
    s = re.sub(r"(\d)\s*k\b", r"\1 nghìn", s)
    s = re.sub(r"(\d)\s*tr\b", r"\1 triệu", s)
    s = re.sub(r"(\d)\s*%", r"\1 phần trăm", s)
    s = re.sub(r"(\d{1,2})\s*[h:](\d{2})\b", r"\1 giờ \2", s)
    s = re.sub(r"(\d{1,2})\s*h\b", r"\1 giờ", s)
    s = re.sub(r"(\d+),(\d+)", r"\1 phẩy \2", s)
    s = re.sub(r"\b0\d(?:[\d.\s-]*\d){7,}\b", lambda m: re.sub(r"\D", "", m.group(0)), s)
    s = re.sub(r"\d[\d.]*\d|\d", _num, s)
    s = "".join(ch if (ch.isalnum() or ch.isspace()) else " " for ch in s)
    for pat, rep in VARIANTS:
        s = re.sub(pat, rep, s)
    return s.split()


def key(tok: str) -> str:
    d = unicodedata.normalize("NFD", tok)
    tone = [c for c in d if c in TONES]
    base = unicodedata.normalize("NFC", "".join(c for c in d if c not in TONES))
    return base + (TONES[tone[-1]] if tone else "")


def lenient(tok: str) -> str:
    return key(LENIENT.get(tok, tok))


def align(r: list[str], h: list[str], kf=key) -> list[tuple[str, str, str]]:
    """Levenshtein + truy vết -> [(op, ref_tok, hyp_tok)], op ∈ {=, S, D, I}."""
    rk, hk = [kf(t) for t in r], [kf(t) for t in h]
    n, m = len(r), len(h)
    D = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        D[i][0] = i
    for j in range(m + 1):
        D[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i][j] = min(D[i - 1][j] + 1, D[i][j - 1] + 1, D[i - 1][j - 1] + (rk[i - 1] != hk[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and D[i][j] == D[i - 1][j - 1] + (rk[i - 1] != hk[j - 1]):
            ops.append(("=" if rk[i - 1] == hk[j - 1] else "S", r[i - 1], h[j - 1]))
            i, j = i - 1, j - 1
        elif i and D[i][j] == D[i - 1][j] + 1:
            ops.append(("D", r[i - 1], ""))
            i -= 1
        else:
            ops.append(("I", "", h[j - 1]))
            j -= 1
    return ops[::-1]
