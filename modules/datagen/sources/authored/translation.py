from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from datetime import datetime
from datetime import timedelta
from typing import Any


TRANSLATION_WORDS = (3, 14)
ASCII_SHARE = 0.9


def not_english_issue(text: Any, names: Iterable[str] = ()) -> str | None:

    t = unicodedata.normalize("NFC", str(text))
    for name in sorted(names, key=len, reverse=True):
        t = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", t, flags=re.I)
    if any(c in _VI_MARKS for c in t.lower()):
        return "holds a Vietnamese diacritic"
    letters = [c for c in t if c.isalpha()]
    if not letters or sum(c.isascii() for c in letters) / len(letters) < ASCII_SHARE:
        return "is not mostly ASCII letters"
    if not any(w in ENGLISH_WORDS for w in re.findall(r"[a-z']+", t.lower())):
        return "has no English message words"
    return None


def is_english_text(text: Any, names: Iterable[str] = ()) -> bool:

    return not_english_issue(text, names) is None and any(w in ENGLISH_WORDS for w in re.findall(r"[a-z']+", str(text).lower()))


_NUMBER = re.compile(r"(?<![\d.,])\d+(?:[.,]\d+)*(?![\d])")


def _vi_number(token: str) -> float | None:

    for sep in (".", ","):
        groups = token.split(sep)
        if len(groups) > 1 and all(len(g) == 3 for g in groups[1:]) and groups[0] and len(groups[0]) <= 3:
            return float("".join(groups))
    try:
        return float(token.replace(",", "."))
    except ValueError:
        return None


def _amounts(text: str) -> set[float]:

    spans = [m.span() for m in _CLOCK.finditer(text)]
    out: set[float] = set()
    for m in _NUMBER.finditer(text):
        value = _vi_number(m.group(0))
        if value is None or value == 1 or any(a <= m.start() < b for a, b in spans) or _NOT_AMOUNT_BEFORE.search(text[: m.start()]):
            continue
        out.add(value)
    return out


def said_numbers(said: str) -> list[set[float]]:

    return [_amounts(r) for r in _readings(said)]


_EN_CLOCK = re.compile(r"(?<![\d:.])(\d{1,2})(?:[:.h](\d{2}))?\s*(a\.?m\.?|p\.?m\.?|o'clock)?(?![\d])", re.I)
_EN_CLAUSE_BREAK = re.compile(r"[!?;,\n]|\.(?!\d)|\b(?:and|but|then)\b", re.I)

_EN_TIME_ACTION = re.compile(r"\b(?:arriv(?:e[sd]?|ing|al)|depart(?:s|ed|ing|ure)?|meet(?:s|ing)?|met)\b", re.I)


def _dot_amount_context(before: str, after: str) -> bool:

    if re.match(r"(?:apiece|per)\b|each(?=\s*(?:$|[,.;!?]))", after, re.I):
        return True
    clause = _EN_CLAUSE_BREAK.split(before)[-1]
    money = list(_EN_MONEY_CONTEXT.finditer(clause))
    if not money:
        return False
    actions = list(_EN_TIME_ACTION.finditer(clause))
    if actions and actions[-1].start() > money[-1].start():
        return False
    events = list(_EN_TIME_EVENT.finditer(clause))
    if events and events[-1].start() > money[-1].start() and _EN_TIME_MODIFIER.match(clause, events[-1].end()):
        return False
    return True


def english_clock_times(text: str) -> set[tuple[int, int]]:

    out: set[tuple[int, int]] = set()
    for word, hour in (("noon", 12), ("midnight", 0)):
        if re.search(rf"(?<![a-z]){word}(?![a-z])", text, re.I):
            out.add((hour, 0))
    for m in _EN_CLOCK.finditer(text):
        if not _is_english_clock(m):
            continue
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if h <= 24 and mi <= 59:
            period = (m.group(3) or "").lower().replace(".", "")
            hours = {h % 12 + 12} if period == "pm" else {h % 12} if period == "am" else {h % 24} if h > 12 else {h % 12, h % 12 + 12}
            out.update((hour, mi) for hour in hours)
    return out


_EN_NUMBER = re.compile(r"(?<![\d.,])\d+(?:,\d{3})*(?:\.\d+)?(?![\d])|(?<![\d.,])\d+(?:\.\d+)?(?![\d])")


_WEEKDAY = re.compile(r"(?<![a-z])(" + "|".join(_WEEKDAYS) + r")(?![a-z])")


def english_day_words(text: Any, names: Iterable[Any] = ()) -> list[tuple[str, str, Any]]:

    s = " " + _fold(text) + " "
    for n in names:
        q = _fold(n)
        if q:
            s = re.sub(rf"(?<![a-z0-9]){re.escape(q)}(?![a-z0-9])", lambda m: " " * len(m.group(0)), s)
    found: list[tuple[int, str, str, Any]] = []
    for pattern, kind, arg in _DAYS:
        for m in list(re.finditer(rf"(?<![a-z])(?:{pattern})(?![a-z])", s)):
            found.append((m.start(), m.group(0), kind, arg))
            s = s[: m.start()] + " " * (m.end() - m.start()) + s[m.end() :]
    for m in _WEEKDAY.finditer(s):
        found.append((m.start(), m.group(0), "weekday", _WEEKDAYS.index(m.group(1))))
    return [(w.strip(), kind, arg) for _, w, kind, arg in sorted(found, key=lambda x: x[0])]


def said_dates(said: str, now: datetime, names: Iterable[Any] = ()) -> list[datetime]:

    from modules.datagen.sources.authored import lints

    words = lints.day_words(said, names)
    out: dict[str, datetime] = {}
    for _, kind, arg in words:
        for k in range(-2, 14):
            d = (now + timedelta(days=k)).replace(hour=12, minute=0, second=0, microsecond=0)
            if lints.day_agrees(kind, arg, d, now):
                out.setdefault(d.strftime("%Y-%m-%d"), d)
    return list(out.values())


def day_issues(english: str, dates: list[datetime], now: datetime, names: Iterable[Any] = ()) -> list[str]:

    from modules.datagen.sources.authored import lints

    out = []
    for word, kind, arg in english_day_words(english, names):
        if not any(lints.day_agrees(kind, arg, d, now) for d in dates):
            when = ", ".join(sorted({d.strftime("%Y-%m-%d") for d in dates})) or "no date"
            out.append(f"{word!r} does not name {when} (now {now.strftime('%Y-%m-%d')})")
    return out
