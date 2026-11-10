from __future__ import annotations

import re
import unicodedata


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
