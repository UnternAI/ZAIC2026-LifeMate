from __future__ import annotations

import re
import unicodedata


def _longest_number(words: list[str], start: int) -> tuple[int, int] | None:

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


def join_codes(text: str) -> str:

    toks = text.split()
    out, i = [], 0
    while i < len(toks):
        t = toks[i]
        nxt = toks[i + 1] if i + 1 < len(toks) else ""
        if (nxt.isdigit() and t.isascii() and t.isalpha() and 1 <= len(t) <= 4
                and not _VI_MARK.search(t) and not _VI_SYL.fullmatch(t.lower())):
            out.append(t.upper() + nxt)
            i += 2
            continue
        out.append(t)
        i += 1
    return " ".join(out)


def post(text: str, item: dict | None = None, steps: tuple[str, ...] = ("itn", "variants", "context")) -> str:
    return post_with_log(text, item, steps)[0]


def post_with_log(text: str, item: dict | None = None, steps: tuple[str, ...] = ("itn", "variants", "context")):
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
    return text, log
