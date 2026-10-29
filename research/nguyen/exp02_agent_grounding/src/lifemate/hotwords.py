from __future__ import annotations

import re
import unicodedata

ENTITY_KEYS = {"name", "title", "label", "location", "place", "room", "contact_name", "display_name", "device_name",
               "restaurant", "station", "playlist", "artist", "album", "show", "channel", "course", "store", "brand"}
HONORIFICS = {"anh", "chị", "em", "cô", "chú", "bác", "ông", "bà", "bạn", "sếp", "thầy", "dì", "cậu", "mợ", "thím", "con", "cháu"}
SENT_SPLIT = re.compile(r"[.!?…:;\n()\[\]\"“”]+")
ID_LIKE = re.compile(r"[\d_@/\\]|^[a-z]+_\w+$")
VI = re.compile(r"[ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]", re.I)


def _clean(s: str) -> str:
    s = unicodedata.normalize("NFC", s)
    s = re.sub(r"[/:,;|()\[\]{}\"“”'’.!?…\-–]+", " ", s)
    return " ".join(s.split())


VN_ONSETS = {"", "b", "c", "ch", "d", "g", "gh", "gi", "h", "k", "kh", "l", "m", "n", "ng", "ngh", "nh", "p", "ph", "q", "r",
             "s", "t", "th", "tr", "v", "x"}
VN_CODAS = {"", "c", "ch", "m", "n", "ng", "nh", "p", "t"}


def _foreign(tok: str) -> bool:

    t = tok.lower()
    if not (t.isascii() and t.isalpha() and len(t) >= 2) or VI.search(t):
        return False
    if re.search(r"[fjwz]|sh|ck|ee", t):
        return True
    onset = re.match(r"[^aeiouy]*", t).group()
    coda = re.search(r"[^aeiouy]*$", t).group()
    return onset not in VN_ONSETS or coda not in VN_CODAS or len(re.findall(r"[aeiouy]+", t)) > 1


def _keep(phrase: str, min_syl: int) -> bool:
    toks = phrase.split()
    if not toks or len(toks) > 6 or ID_LIKE.search(phrase.lower()):
        return False
    if any(c.isdigit() for c in phrase):
        return False
    return len(toks) >= min_syl or any(_foreign(t) for t in toks)


def _walk(o, out: list[str]):
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ENTITY_KEYS and isinstance(v, str):
                out.append(v)
            else:
                _walk(v, out)
    elif isinstance(o, list):
        for v in o:
            _walk(v, out)


def _caps_phrases(text: str) -> list[str]:
    """Cụm từ viết hoa liên tiếp, không phải từ đầu câu."""
    out = []
    for sent in SENT_SPLIT.split(unicodedata.normalize("NFC", text or "")):
        toks = re.findall(r"[^\W\d_]+", sent)
        cur = []
        for i, t in enumerate(toks):
            if i > 0 and t[0].isupper():
                cur.append(t)
            else:
                if cur:
                    out.append(" ".join(cur))
                cur = []
        if cur:
            out.append(" ".join(cur))
    return out


def _strip_honorific(name: str) -> str:
    toks = name.split()
    while toks and toks[0].lower() in HONORIFICS:
        toks = toks[1:]
    return " ".join(toks)


def build_hotwords(item: dict, app_names: dict[str, str] | None = None, mode: str = "history+profile",
                   max_n: int = 20, min_syl: int = 2) -> list[str]:
    """mode: none | history | history+profile | all (thêm name_vi của app đã cài). Trả về cụm CHỮ HOA, không trùng."""
    if mode == "none":
        return []
    cands: list[str] = []
    for h in item.get("history", []):
        if h.get("role") != "assistant":
            continue
        raw: list[str] = []
        for r in h.get("tool_results") or []:
            _walk(r, raw)
        for c in h.get("tool_calls") or []:
            _walk(c.get("arguments") or {}, raw)
            q = (c.get("arguments") or {}).get("query")
            if isinstance(q, str):
                raw.append(q)
        raw += _caps_phrases(h.get("text", ""))
        for s in raw:
            s = _clean(s)
            cands += [s, _strip_honorific(s)]
    if mode in ("history+profile", "all"):
        prof = item.get("context", {}).get("user_profile", {})
        if prof.get("name"):
            n = _clean(prof["name"])
            cands += [n, _strip_honorific(n)]
        if prof.get("city"):
            cands.append(_clean(prof["city"]))
        for k in ("home_address", "work_address"):
            for seg in str(prof.get(k, "")).split(","):
                seg = _clean(re.sub(r"^\s*\d+[\w/]*\s+", "", seg))
                cands.append(seg)
    if mode == "all" and app_names:
        for app in item.get("context", {}).get("installed_apps", {}):
            if app in app_names:
                cands.append(_clean(app_names[app]))
    out, seen = [], set()
    for c in cands:
        if not c or not _keep(c, min_syl):
            continue
        u = c.upper()
        if u not in seen:
            seen.add(u)
            out.append(u)
        if len(out) >= max_n:
            break
    return out


def format_hotwords(words: list[str], score: float | None = None) -> str | None:

    if not words:
        return None
    return "/".join(w if score is None else f"{w} :{score}" for w in words)
