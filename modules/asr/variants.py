"""Variant-only postprocessing used by Gip v3; no entity dictionary."""
PUNCT = ".,;:!?…\"'()[]"

def _split_punct(tok: str) -> tuple[str, str, str]:
    a = len(tok) - len(tok.lstrip(PUNCT))
    b = len(tok.rstrip(PUNCT))
    return tok[:a], tok[a:b], tok[b:]


VARIANT_MAP = {"dùm": "giùm", "ngàn": "nghìn", "tỉ": "tỷ"}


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
