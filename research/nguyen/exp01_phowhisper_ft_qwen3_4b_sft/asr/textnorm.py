import re, unicodedata


def _num_token(m):
    s = m.group(0)
    raw = s.replace(".", "").replace(",", "")
    if re.fullmatch(r"0\d+", raw):
        return " " + " ".join(DIG[int(c)] for c in raw) + " "
    try:
        return " " + int_words(int(raw)) + " "
    except ValueError:
        return " " + s + " "


def _canon_tone(tok):

    d = unicodedata.normalize("NFD", tok)
    tone = [c for c in d if c in TONE_MARKS]
    if not tone:
        return tok
    base = unicodedata.normalize("NFC", "".join(c for c in d if c not in TONE_MARKS))
    return base + TONE_MARKS[tone[-1]]


def number_spans(ref):

    toks = norm(ref).split()
    spans, cur = [], []
    for t in toks:
        if t in NUM_CANON:
            cur.append(t)
        else:
            if len(cur) >= 2:
                spans.append(" ".join(cur))
            cur = []
    if len(cur) >= 2:
        spans.append(" ".join(cur))
    return spans


NUM_CANON = {_canon_tone(w) for w in NUM_WORDS}
