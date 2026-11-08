from __future__ import annotations
import json, re, unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path
from equiv import tn, foreign_token, VN_SYL

HERE = Path(__file__).resolve().parent
from data_policy import train_path
PROTECT_EN = set()
STOP_TONE = re.compile(r'(c|ch|p|t)$')
TONE_OK_STOP = {'', '́', '̣'}


def strip(t):
    return ''.join(c for c in unicodedata.normalize('NFD', t) if unicodedata.category(c) != 'Mn').replace('đ', 'd')


def vn_valid(t: str) -> bool:

    b = strip(t)
    if not VN_SYL.match(b): return False
    tones = [c for c in unicodedata.normalize('NFD', t) if c in '̣̀́̃̉']
    if len(tones) > 1: return False
    if STOP_TONE.search(b) and (tones[0] if tones else '') not in TONE_OK_STOP: return False
    return True


class Lexicon:
    def __init__(self, vi: Counter, en: Counter, reading: dict, common_words=()):
        self.vi, self.en, self.reading = vi, en, reading
        self.common = {w for w in common_words
                       if w.isalpha() and w.isascii() and len(w) >= 3 and foreign_token(w)}
        self.en_frequent = {w for w, c in en.items() if c >= 2}
        self.common_by_len = {}
        for w in self.common: self.common_by_len.setdefault(len(w), []).append(w)

    @classmethod
    @lru_cache(maxsize=8)
    def build(cls, manifest_dir, exclude_group: str, common_words_path=None) -> 'Lexicon':
        if not exclude_group:
            raise ValueError('An excluded evaluation group is required for development lexicons')
        man = train_path(manifest_dir)
        common_words = json.loads(train_path(common_words_path).read_text(encoding='utf-8')) if common_words_path else []
        vi, en, reading = Counter(), Counter(), {}
        def add(text):
            for t in tn.norm(text):
                if not t.isalpha(): continue
                if foreign_token(t): en[t] += 1
                elif vn_valid(t): vi[t] += 1
        for f in ('btc_train', 'external', 'tts141', 'synth_en_tts'):
            for l in train_path(man / f'{f}.jsonl').read_text(encoding='utf-8').splitlines():
                if not l.strip(): continue
                r = json.loads(l)
                train_path(r['audio'])
                if f == 'btc_train' and r.get('group') in {exclude_group, 'holdout_0'}: continue
                if f == 'synth_en_tts':
                    if r['split'] != 'train': continue
                    for term in r['extra'].get('terms', []):
                        tt = tn.norm(term['term']); rd = tn.norm(term['reading'].replace('-', ' '))
                        for t in tt:
                            if foreign_token(t): en[t] += 1
                        if tt and rd: reading.setdefault(tuple(tn.key(x) for x in rd), ' '.join(tt))
                    continue
                add(r['text'])
        return cls(vi, en, reading, common_words)

    def known_en(self, t, ctx=()):
        return t in self.en or t in ctx or t in self.common

    def known_vi(self, t, min_count=2):
        return self.vi.get(t, 0) >= min_count


def ctx_terms(evidence_keyseqs, raw_strings=()):

    out = set()
    for s in raw_strings:
        for t in tn.norm(s):
            if foreign_token(t): out.add(t)
    return out


def choose_en(m: str, w: str, lex: Lexicon, ctx=(), protect=frozenset(), gated=True) -> bool:

    mt, wt = m.split(), w.split()
    if not wt or (set(mt) | set(wt)) & protect: return False
    if not all(foreign_token(t) and len(t) >= 3 for t in wt): return False
    if not (len(mt) > len(wt) or any(foreign_token(t) for t in mt)): return False
    if gated and not all(lex.known_en(t, ctx) for t in wt): return False
    return True


def _ed(a, b, cap=3):
    if abs(len(a) - len(b)) > cap: return cap + 1
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j-1] + 1, p + (a[i-1] != b[j-1]))
    return d[len(b)]


def _best(b, pool, cap):
    best, bd = [], cap + 1
    for w in pool:
        dd = _ed(b, strip(w), cap)
        if dd < bd: best, bd = [w], dd
        elif dd == bd and w not in best: best.append(w)
    return (best[0] if len(best) == 1 else None) if bd <= cap else False


@lru_cache(maxsize=200000)
def _nearest_static(b, lex_id):
    lex = _LEX_REG[lex_id]; cap = 1 if len(b) <= 6 else 2
    for tier, pool in (('train', lex.en_frequent), ('common', lex.common_by_len)):
        r = _best(b, pool if isinstance(pool, set) else [w for L in range(len(b) - cap, len(b) + cap + 1) for w in pool.get(L, ())], cap)
        if r is not False: return (r, tier) if r else None
    return None


_LEX_REG = {}


def nearest_en(t, lex: Lexicon, ctx=()):

    b = strip(t)
    if len(b) < 4: return None
    cap = 1 if len(b) <= 6 else 2
    if ctx:
        r = _best(b, ctx, cap)
        if r is not False: return (r, 'ctx') if r else None
    _LEX_REG.setdefault(id(lex), lex)
    return _nearest_static(b, id(lex))


def spell_check(tokens: list[str], lex: Lexicon, ctx=(), correct=('ctx', 'train', 'common')):

    out, flags, i = [], [], 0
    while i < len(tokens):
        t = tokens[i]
        hit = None
        for n in (4, 3, 2):
            key = tuple(tn.key(x) for x in tokens[i:i+n])
            if len(key) == n and key in lex.reading and all(x in ctx for x in lex.reading[key].split()):
                hit = (n, lex.reading[key]); break
        if hit:
            flags.append((i, ' '.join(tokens[i:i+hit[0]]), 'reading', hit[1]))
            out += (hit[1].split() if 'ctx' in correct else tokens[i:i+hit[0]]); i += hit[0]; continue
        if not t.isalpha(): out.append(t); i += 1; continue
        if foreign_token(t):
            if not lex.known_en(t, ctx):
                r = nearest_en(t, lex, ctx); sug = r[0] if r else None; flags.append((i, t, 'en_unknown', sug))
                out.append(sug if (r and r[1] in correct) else t)
            else: out.append(t)
        elif not vn_valid(t):
            r = nearest_en(t, lex, ctx); sug = r[0] if r else None; flags.append((i, t, 'vi_invalid', sug))
            out.append(sug if (r and r[1] in correct) else t)
        elif not lex.known_vi(t):
            flags.append((i, t, 'vi_rare', None)); out.append(t)
        else: out.append(t)
        i += 1
    return out, flags
