from __future__ import annotations
import json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from . import textnorm_frozen as tn
from . import equiv

SOURCES = ('main', 'alt_plain', 'alt_whisper')


def toks(text: str) -> list[str]:
    return tn.norm(text or '')


def _align(a: list[str], b: list[str]):
    """Levenshtein trên khoá đồng nghĩa equiv.tok_keys (dùm = giùm, café = cafe, chín lăm ~ chín năm...);
    trả opcodes (tag, i1, i2, j1, j2) gộp liên tiếp, xác định."""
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


def build(hyps: dict[str, str]) -> dict:
    """hyps: {'main': ..., 'alt_plain': ..., 'alt_whisper': ...}; bản thiếu được bỏ qua."""
    srcs = [s for s in SOURCES if hyps.get(s) is not None]
    assert srcs and srcs[0] == 'main', 'cần có main'
    T = {s: toks(hyps[s]) for s in srcs}
    main = T['main']; n = len(main)
    regions, L, R = [], {}, {}
    for s in srcs[1:]:
        ops = _align(main, T[s]); lo, hi = {}, {}
        def put(i, j):
            lo[i] = min(lo.get(i, j), j); hi[i] = max(hi.get(i, j), j)
        for tag, i1, i2, j1, j2 in ops:
            if tag == 'equal':
                for k in range(i2 - i1 + 1): put(i1 + k, j1 + k)
            else:
                regions.append([i1, i2]); put(i1, j1); put(i2, j2)
        put(0, 0); put(n, len(T[s])); L[s], R[s] = lo, hi
    regions.sort()
    slots = []
    for r in regions:
        if slots and (r[0] < slots[-1][1] or r[0] == slots[-1][0] == slots[-1][1] == r[1]
                      or (r[0] == slots[-1][1] and (r[0] == r[1] or slots[-1][0] == slots[-1][1]))):
            slots[-1][1] = max(slots[-1][1], r[1])
        else:
            slots.append(list(r))
    out = []
    SF = {s: [equiv.surface(T[s], i) for i in range(len(T[s]))] for s in srcs}
    for k, (i1, i2) in enumerate(slots, 1):
        opts = {}; fk = {}
        for s in srcs:
            if s == 'main': j1, j2 = i1, i2
            else:
                j1, j2 = L[s].get(i1), R[s].get(i2)
                assert j1 is not None and j2 is not None, (s, i1, i2)
            opts[s] = ' '.join(T[s][j1:j2])

            ctx = SF['main'][max(i1 - 1, 0):i1] + SF[s][j1:j2] + SF['main'][i2:i2 + 1]
            fk[s] = tuple(tn.key(w) for w in equiv.collapse(ctx))
        if len(set(fk.values())) > 1 and len({''.join(v) for v in fk.values()}) > 1:

            out.append(dict(id=f's{k}', start=i1, end=i2, options=opts))
    for k, sl in enumerate(out, 1): sl['id'] = f's{k}'
    return dict(sources=srcs, raw={s: hyps[s] for s in srcs}, tokens=T, slots=out)


def reconstruct(b: dict, src: str) -> list[str]:
    main, res, pos = b['tokens']['main'], [], 0
    for sl in b['slots']:
        res += main[pos:sl['start']]; res += sl['options'][src].split() if sl['options'][src] else []
        pos = sl['end']
    return res + main[pos:]


def coverage_ok(b: dict) -> bool:
    """Mọi bản dựng lại được từ main + slot, tới mức đồng nghĩa (slot chỉ khác từ đồng nghĩa đã được bỏ)."""
    return all(''.join(equiv.seq_key(reconstruct(b, s))) == ''.join(equiv.seq_key(b['tokens'][s])) for s in b['sources'])


def _slot_text(sl, srcs):
    return '[' + ' | '.join(sl['options'][s] or '∅' for s in srcs) + ']'


def render(b: dict, history: bool = False, flags: dict | None = None, check: dict | None = None,
           lang: dict | None = None) -> str:

    srcs = b['sources']; head = '<user_speech turn="history">' if history else '<user_speech>'
    lines = [head, f"main: {b['raw']['main']}"]
    if not history and b['slots']:
        lines += [f"{s}: {b['raw'][s]}" for s in srcs[1:]]
    lines.append('diff: ' + ('; '.join(f"{sl['id']}={_slot_text(sl, srcs)}" for sl in b['slots']) or 'none'))
    if check:
        if check['checked'].split() != b['tokens']['main']:
            lines.append(f"checked: {check['checked']}")
        if check['spell']:
            lines.append('spell: ' + '; '.join(check['spell']))
    if lang:
        parts = [f"{s_} EN_VI[{', '.join(lang[s_]['en_vi'])}]" for s_ in srcs
                 if lang.get(s_, {}).get('en_vi') and (s_ == 'main' or b['slots'])]
        if parts: lines.append('lang: ' + '; '.join(parts))
    if flags:
        lines.append('flags: ' + '; '.join(f'{k} {" ".join(v)}' for k, v in flags.items()))
    lines.append('</user_speech>')
    return '\n'.join(lines)


def render_json(b: dict) -> dict:
    d = {s: b['raw'][s] for s in b['sources']} if b['slots'] else {'main': b['raw']['main']}
    d['diff'] = [{'id': sl['id'], 'options': [sl['options'][s] for s in b['sources']]} for sl in b['slots']]
    return d
