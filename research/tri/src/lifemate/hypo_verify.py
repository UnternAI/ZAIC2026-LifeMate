from __future__ import annotations

import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

from .data import read_wav
from .speech_verify import entity_strings
from .textnorm import norm


def entities(results) -> list[list[str]]:
    out = []
    for r in results:
        for s in entity_strings(r):
            w = norm(s)
            if w and len(w) <= 6 and not any(ch.isdigit() for t in w for ch in t) and w not in out:
                out.append(w)
    return out


def hypotheses(toks: list[str], cands: list[list[str]], sim: float = 0.6) -> list[tuple[int, int, list[str], float]]:

    out, text = [], " ".join(toks)
    for e in cands:
        if " ".join(e) in text:
            continue
        fe, k = fold(" ".join(e)), len(e)
        for L in {max(1, k - 1), k, k + 1}:
            for a in range(0, len(toks) - L + 1):
                w = toks[a:a + L]
                s = SequenceMatcher(None, fold(" ".join(w)), fe).ratio()
                if s >= sim and w != e:
                    out.append((a, a + L, e, s))
    return out


class HypoVerifier:
    def __init__(self, scorer, split_dir: Path, th: float = -6.0, margin: float = 1.0, sim: float = 0.6):
        self.scorer, self.split_dir, self.th, self.margin, self.sim = scorer, Path(split_dir), th, margin, sim
