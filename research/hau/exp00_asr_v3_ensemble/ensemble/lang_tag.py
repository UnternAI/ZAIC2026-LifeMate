from __future__ import annotations
import json, re, unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from equiv import tn, foreign_token
from term_control import Lexicon, strip, vn_valid, _ed

HERE = Path(__file__).resolve().parent


def ekey(w):

    s = w.lower()
    for a, b in (('ph', 'f'), ('th', 't'), ('sh', 's'), ('ch', 'c'), ('ck', 'k'), ('qu', 'kw'), ('x', 'ks'), ('c(?=[eiy])', 's'),
                 ('c', 'k'), ('q', 'k'), ('j', 'z'), ('z', 's'), ('w', 'u'), ('y', 'i'), ('h', ''), ('ee', 'i'), ('oo', 'u'), ('ea', 'i')):
        s = re.sub(a, b, s)
    s = re.sub(r'e$', '', s)
    return re.sub(r'(.)\1+', r'\1', s)


def close(vk, ek):

    if not vk or not ek or abs(len(vk) - len(ek)) > 3: return False
    return _ed(vk, ek, 3) <= max(1, len(ek) // 3)


_LM = {}


def get_lm(lex: Lexicon) -> 'LangModel':
    if id(lex) not in _LM: _LM[id(lex)] = LangModel(lex)
    return _LM[id(lex)]


class LangModel:
    def __init__(self, lex: Lexicon):

        self.lex = lex
        self.uni, self.bi = Counter(), Counter()
        en = {w for w, c in lex.en.items() if c >= 2}
        self.en_by_key = {}
        for w in en:
            if len(w) < 4: continue
            self.en_by_key.setdefault(ekey(w), set()).add(w)
