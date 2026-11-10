from __future__ import annotations
import re, sys, unicodedata
from pathlib import Path
if __package__:
    from . import textnorm_frozen as tn
else:
    import textnorm_frozen as tn


def _strip(t):
    return ''.join(c for c in unicodedata.normalize('NFD', t) if unicodedata.category(c) != 'Mn')


def tok_keys(tokens: list[str]) -> list[str]:

    return [tn.key(surface(tokens, i)) for i in range(len(tokens))]


def seq_surface(tokens: list[str]) -> list[str]:

    return collapse([surface(tokens, i) for i in range(len(tokens))])


def seq_key(tokens: list[str]) -> tuple:
    return tuple(tn.key(w) for w in seq_surface(tokens))


def same(a, b) -> bool:

    ta = a if isinstance(a, list) else tn.norm(a); tb = b if isinstance(b, list) else tn.norm(b)
    return seq_key(ta) == seq_key(tb)
