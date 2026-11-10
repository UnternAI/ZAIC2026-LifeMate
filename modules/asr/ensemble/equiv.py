from __future__ import annotations
import re, sys, unicodedata
from pathlib import Path
from . import textnorm_frozen as tn

VN_SYL = re.compile(r'^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|b|c|d|g|h|k|l|m|n|p|r|s|t|v|x)?(uye|uya|uyu|oai|oay|uoi|uou|ieu|yeu|ai|ao|au|ay|eo|eu|ia|ie|iu|oa|oe|oi|oo|ua|ue|ui|uo|uu|uy|ye|a|e|i|o|u|y)(ch|ng|nh|c|m|n|p|t)?$')


def foreign_token(t):
    base = ''.join(c for c in unicodedata.normalize('NFD', t) if unicodedata.category(c) != 'Mn').replace('đ', 'd')
    return base.isalpha() and base.isascii() and not VN_SYL.match(base)

ALWAYS = {'dùm': 'giùm', 'tui': 'tôi', 'hông': 'không', 'hổng': 'không', 'hem': 'không',
          'ừ': 'ờ', 'ừm': 'ờ', 'ưm': 'ờ', 'ạ': 'à', 'nhé': 'nha', 'nhen': 'nha', 'nghen': 'nha',
          'vầy': 'vậy', 'dzậy': 'vậy', 'rứa': 'vậy', 'ổng': 'ông', 'ni': 'này', 'nớ': 'đó',
          'ngàn': 'nghìn', 'tỉ': 'tỷ', 'gởi': 'gửi'}
FINAL_PARTICLE = {'nghe': 'nha', 'hen': 'nha'}
TENS = set('hai ba bốn năm sáu bảy tám chín'.split())
NUMW = TENS | set('không một mười mươi trăm nghìn ngàn triệu tỷ tỉ lẻ linh'.split())
UNITS = set('một hai ba bốn năm sáu bảy tám chín'.split())
UNIT_FORM = {'lăm': 'năm', 'nhăm': 'năm', 'mốt': 'một', 'tư': 'bốn', 'linh': 'lẻ'}
PHRASE = {('bữa', 'nay'): ('hôm', 'nay')}


def _strip(t):
    return ''.join(c for c in unicodedata.normalize('NFD', t) if unicodedata.category(c) != 'Mn')


def surface(tokens: list[str], i: int) -> str:
    """Dạng chuẩn đồng nghĩa của tokens[i] (vẫn là chữ đọc được)."""
    w, prev = tokens[i], tokens[i-1] if i else None
    if w in ALWAYS: return ALWAYS[w]
    if w in FINAL_PARTICLE and i == len(tokens) - 1: return FINAL_PARTICLE[w]
    if w in UNIT_FORM and prev in NUMW: return UNIT_FORM[w]
    if w == 'chấm' and prev in NUMW and i + 1 < len(tokens) and tokens[i+1] in NUMW: return 'phẩy'
    if foreign_token(w): return _strip(w)
    return w


def tok_keys(tokens: list[str]) -> list[str]:
    """A: khoá so sánh từng từ, cùng độ dài với tokens."""
    return [tn.key(surface(tokens, i)) for i in range(len(tokens))]


def seq_surface(tokens: list[str]) -> list[str]:
    """A + B: chuỗi chuẩn đồng nghĩa (độ dài có thể đổi)."""
    return collapse([surface(tokens, i) for i in range(len(tokens))])


def collapse(s: list[str]) -> list[str]:
    """B trên chuỗi đã qua surface()."""
    out, i = [], 0
    while i < len(s):
        if tuple(s[i:i+2]) in PHRASE: out += PHRASE[tuple(s[i:i+2])]; i += 2; continue
        if s[i] == 'mươi' and out and out[-1] in TENS and i + 1 < len(s) and s[i+1] in UNITS: i += 1; continue
        if s[i] == 'bao' and i + 1 < len(s) and s[i+1] == 'nhiêu': i += 1; continue
        out.append(s[i]); i += 1
    return out


def seq_key(tokens: list[str]) -> tuple:
    return tuple(tn.key(w) for w in seq_surface(tokens))


def same(a, b) -> bool:
    """Hai đoạn (chuỗi hoặc list token) cùng nghĩa theo A + B?"""
    ta = a if isinstance(a, list) else tn.norm(a); tb = b if isinstance(b, list) else tn.norm(b)
    return seq_key(ta) == seq_key(tb)
