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


DATE_FORMATS = ("date", "date-time")
_ISO_DATE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")

_ISO_VALUE = re.compile(r"\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")


def speech_lines(text: str) -> dict[str, str]:

    text = text or ""
    if "<user_speech" not in text:
        return {"main": text.strip()}
    out = {}
    for raw in text.splitlines():
        m = re.match(r"\s*(main|alt\w*):\s?(.*)$", raw)
        if m:
            out[m.group(1)] = m.group(2).strip()
    return out or {"main": text.strip()}


@dataclass(frozen=True)
class Conflict:
    param: str
    sent: str
    phrase: str
    resolved: date

    @property
    def fixed(self) -> str:

        return self.resolved.isoformat() + self.sent[10:]


def _date_of(s) -> date | None:
    if not isinstance(s, str) or not _ISO_DATE.match(s.strip()):
        return None
    try:
        return date.fromisoformat(s.strip()[:10])
    except ValueError:
        return None


def _from_evidence(value: str, evidence: str) -> bool:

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


_NUMTOK = re.compile(r"\d{1,3}(?:[.,]\d{3})+|\d+(?:[.,]\d{1,2})?")


_NB = r"(?<![\d.,])"


UNIT_RATIOS = (100, 10**3, 10**6, 10**9)
NUM_WINDOW = (0.1, 10.0)


@dataclass(frozen=True)
class NumberConflict:
    param: str
    sent: float
    phrase: str
    stated: float


def _compose(parts: list[tuple[float, int | None, bool]]) -> float | None:

    if len(parts) == 1:
        n, s, half = parts[0]
        if half and s is None:
            return None
        return n * (s or 1) + (s * 0.5 if half else 0)
    scales = [s for _, s, _ in parts]
    if None in scales or any(h for _, _, h in parts[:-1]) or any(a <= b for a, b in zip(scales, scales[1:])):
        return None
    return sum(n * s for n, s, _ in parts) + (scales[-1] * 0.5 if parts[-1][2] else 0)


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


MAX_RELAXED = 3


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

    return isinstance(spec, dict) and spec.get("type") == "string" and not any(k in spec for k in ("enum", "format", "x-ref"))


def _texty(v) -> bool:

    return isinstance(v, str) and any(t.strip(_PUNCT).isalpha() for t in v.split())


def _shorten(v: str) -> str | None:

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
