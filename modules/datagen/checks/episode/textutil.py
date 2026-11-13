from __future__ import annotations

import datetime
import json
import re
import unicodedata
from typing import Any
from typing import Iterator


def norm(text: object) -> str:

    return re.sub(
        r"\s+", " ", unicodedata.normalize("NFC", str(text)).casefold()
    ).strip()


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text, flags=re.UNICODE)


def span_f1(value: object, text: str) -> float:

    from common.scoring import token_f1

    v, t = words(norm(value)), words(norm(text))
    if not v or not t:
        return token_f1(value, text)
    best = 0.0
    for n in range(max(1, len(v) // 2), min(len(t), 2 * len(v)) + 1):
        for i in range(len(t) - n + 1):
            best = max(best, token_f1(" ".join(v), " ".join(t[i : i + n])))
    return best


def vi_share(text: str) -> float:

    ws = re.findall(r"[^\W\d_]+", QUOTED.sub(" ", text).lower())
    return sum(any(c in VI_MARKS for c in w) for w in ws) / len(ws) if ws else 0.0


def sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text or "") if s.strip()]


def names_option(note: str, value: object) -> bool:

    phrase = re.sub(r"[_\-\s]+", " ", fold(value)).strip()
    if len(phrase) < 4:
        return False
    return re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", fold(note)) is not None


def contains_term(text: str, term: str) -> bool:

    t = norm(term)
    return (
        bool(t) and re.search(rf"(?<!\w){re.escape(t)}(?!\w)", norm(text)) is not None
    )


def _spoken_words(value: object) -> str:
    from modules.datagen.sources.asr.base import to_spoken

    return norm(to_spoken(str(value)))


def _phrase(words: str) -> str:

    return " ".join(re.escape(w) for w in words.split(" "))


def reference_year(current_time: Any) -> int | None:

    m = re.match(r"\s*(\d{4})-\d{2}-\d{2}", str(current_time or ""))
    return int(m.group(1)) if m else None


def spoken_value_in(value: Any, spoken: str, *, now_year: int | None = None) -> bool:

    s = str(value)
    if not s.strip():
        return False
    if contains_term(spoken, s):
        return True
    text = norm(spoken)
    if not re.fullmatch(r"-?\d+", s) and (w := _spoken_words(value)) and contains_term(text, w):
        return True
    if isinstance(value, str) and _iso_datetime_in(s, text, now_year):
        return True
    patterns = _iso_date_patterns(s, now_year) if isinstance(value, str) else []
    patterns += _half_patterns(value)
    return any(re.search(p, text) for p in patterns)


def parse_number(s: str) -> float | None:

    for sep in (".", ","):
        groups = s.split(sep)
        if (
            len(groups) > 1
            and all(len(g) == 3 and g.isdigit() for g in groups[1:])
            and groups[0].isdigit()
        ):
            s = s.replace(sep, "")
            break
    s = s.replace(",", ".")
    if s.count(".") > 1:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def numbers_in_text(text: str) -> list[float]:

    out: list[float] = []
    for m in _NUM_RE.finditer(digitize(text)):
        v = parse_number(m.group(1))
        if v is None:
            continue
        out.append(v)
        if m.group(2):
            mult = _SUFFIX[m.group(2)]
            out.append(v * mult + (mult / 2 if m.group(3) else 0))
    return out + _year_counts(text)


def same_number(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))


def has_number(value: float, text: str) -> bool:
    return any(same_number(value, x) for x in numbers_in_text(text))


def times_in_text(text: str) -> set[str]:

    d = digitize(text)
    out: set[str] = set()
    for m in _TIME_RE.finditer(d):
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if m.group(3):
            mi = 30
        if m.group(4):
            h, mi = h - 1, 60 - int(m.group(5))
        if h > 23 or mi > 59 or h < 0:
            continue
        out.add(f"{h:02d}:{mi:02d}")
        if h < 12 and _PM.search(d[m.end() : m.end() + 14]):
            out.add(f"{h + 12:02d}:{mi:02d}")
    return out


def dates_in_text(text: str) -> tuple[set[str], set[tuple[int, int]], set[int]]:

    d = digitize(text)
    iso = set(re.findall(r"\d{4}-\d{2}-\d{2}", d))
    md = {(int(m.group(2)), int(m.group(1))) for m in _DM_RE.finditer(d)}
    return iso, md, {int(x) for x in _DAY_RE.findall(d)}


def leaves(obj: Any, path: str = "") -> Iterator[tuple[str, Any]]:

    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, obj


def result_ids(obj: Any) -> set[str]:

    out: set[str] = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if (
                (k == "id" or k.endswith("_id"))
                and isinstance(v, (str, int))
                and len(str(v)) >= 3
            ):
                out.add(str(v))
            out |= result_ids(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= result_ids(v)
    return out


def ref_pairs(schema: dict, args: dict) -> list[tuple[str, str]]:

    out: list[tuple[str, str]] = []
    for k, spec in ((schema.get("parameters") or {}).get("properties") or {}).items():
        ref = spec.get("x-ref") or (spec.get("items") or {}).get("x-ref")
        if k in args and ref:
            vals = args[k] if isinstance(args[k], list) else [args[k]]
            out += [(str(v), str(ref).split(".", 1)[0]) for v in vals]
    return out


def ref_values(schema: dict, args: dict) -> list[str]:

    return [v for v, _ in ref_pairs(schema, args)]


def id_shape(identifier: str) -> re.Pattern[str]:

    pat = r"\d+".join(re.escape(p) for p in re.split(r"\d+", identifier))
    return re.compile(r"(?<![\w.])" + pat + r"(?!\w)")


def message_text(msg: dict) -> str:

    parts: list[str] = []
    content = msg.get("content")
    if isinstance(content, str):
        parts.append(content)
    elif content is not None:
        parts.append(json.dumps(content, ensure_ascii=False))
    for c in msg.get("tool_calls") or []:
        fn = c.get("function", c)
        a = fn.get("arguments")
        try:
            parts.append(
                json.dumps(
                    json.loads(a) if isinstance(a, str) else a, ensure_ascii=False
                )
            )
        except ValueError:
            parts.append(str(a))
    return "\n".join(parts)


def visible_text(messages: list[dict]) -> str:
    return "\n".join(message_text(m) for m in messages)
