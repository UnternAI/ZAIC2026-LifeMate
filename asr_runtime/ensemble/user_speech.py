from __future__ import annotations
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if __package__:
    from . import equiv, textnorm_frozen as tn
else:
    import equiv
    import textnorm_frozen as tn


def toks(text: str) -> list[str]:
    return tn.norm(text or '')


def _align(a: list[str], b: list[str]):

    ka, kb = equiv.tok_keys(a), equiv.tok_keys(b)
    n, m = len(a), len(b)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i-1][j-1] + (ka[i-1] != kb[j-1]), d[i-1][j] + 1, d[i][j-1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i-1][j-1] + (ka[i-1] != kb[j-1]):
            ops.append(('equal' if ka[i-1] == kb[j-1] else 'diff', i-1, i, j-1, j)); i, j = i-1, j-1
        elif i and d[i][j] == d[i-1][j] + 1:
            ops.append(('diff', i-1, i, j, j)); i -= 1
        else:
            ops.append(('diff', i, i, j-1, j)); j -= 1
    ops.reverse()
    merged = []
    for op in ops:
        if merged and merged[-1][0] == op[0] == 'diff':
            t, i1, _, j1, _ = merged[-1]; merged[-1] = ('diff', i1, op[2], j1, op[4])
        else:
            merged.append(op)
    return merged


def reconstruct(b: dict, src: str) -> list[str]:
    main, res, pos = b['tokens']['main'], [], 0
    for sl in b['slots']:
        res += main[pos:sl['start']]; res += sl['options'][src].split() if sl['options'][src] else []
        pos = sl['end']
    return res + main[pos:]


def coverage_ok(b: dict) -> bool:

    return all(''.join(equiv.seq_key(reconstruct(b, s))) == ''.join(equiv.seq_key(b['tokens'][s])) for s in b['sources'])


def render_json(b: dict) -> dict:
    d = {s: b['raw'][s] for s in b['sources']} if b['slots'] else {'main': b['raw']['main']}
    d['diff'] = [{'id': sl['id'], 'options': [sl['options'][s] for s in b['sources']]} for sl in b['slots']]
    return d
