from __future__ import annotations
import hashlib
from copy import deepcopy
from . import textnorm as tn
from . import equiv

SOURCES = ('main', 'alt_plain', 'alt_whisper')


def attach_blocks(sample: dict, hypotheses: dict, *, rule_safety=False) -> dict:

    result = deepcopy(sample)
    turns = [h for h in result.get('history', []) if h.get('role') == 'user'] + [result]
    audios = [turn['audio'] for turn in turns]
    if len(set(audios)) != len(audios):
        raise ValueError('Duplicate audio within a session')
    for i, turn in enumerate(turns):
        hyps = hypotheses.get(turn['audio'], {})
        if any(not isinstance(hyps.get(src), str) for src in ('main', 'alt_whisper')):
            raise ValueError('Every audio needs main and alt_whisper hypotheses')
        block = build(hyps, safe=rule_safety)
        if not coverage_ok(block):
            raise ValueError('ASR alignment coverage failed')
        turn['user_speech'] = render(block, history=i < len(turns) - 1)
    return result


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


def _build_safe(hyps: dict[str, str]) -> dict:
    """Keep opaque raw spans; do not equate words, case, numbers or punctuation.

    A whole-utterance slot costs more tokens but avoids a second semantic
    normalizer. This opt-in format needs a separate downstream evaluation.
    """
    srcs = [s for s in SOURCES if hyps.get(s) is not None]
    if not srcs or srcs[0] != 'main' or any(not isinstance(hyps[s], str) for s in srcs):
        raise ValueError('safe hypotheses require main and string values')
    raw = {s: hyps[s] for s in srcs}
    tokens = {s: raw[s].split() for s in srcs}
    slots = []
    if any(raw[s] != raw['main'] for s in srcs[1:]):
        slots = [dict(id='s1', start=0, end=len(tokens['main']), options=dict(raw))]
    return dict(sources=srcs, raw=raw, tokens=tokens, slots=slots,
                mode='raw_preserving_v1',
                source_hashes={s: hashlib.sha256(raw[s].encode('utf-8')).hexdigest() for s in srcs})


def build(hyps: dict[str, str], *, safe: bool = False) -> dict:
    """hyps: {'main': ..., 'alt_plain': ..., 'alt_whisper': ...}; bản thiếu được bỏ qua."""
    if type(safe) is not bool:
        raise ValueError('safe must be a bool')
    if safe:
        return _build_safe(hyps)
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
    if 'mode' in b or 'source_hashes' in b:
        return b.get('mode') == 'raw_preserving_v1' and strict_coverage_ok(b)
    return all(''.join(equiv.seq_key(reconstruct(b, s))) == ''.join(equiv.seq_key(b['tokens'][s])) for s in b['sources'])


def strict_coverage_ok(b: dict) -> bool:

    try:
        if b.get('mode') != 'raw_preserving_v1':
            return False
        srcs = b['sources']
        if not srcs or srcs[0] != 'main' or len(set(srcs)) != len(srcs) or set(srcs) - set(SOURCES):
            return False
        if any(set(b[key]) != set(srcs) for key in ('raw', 'tokens', 'source_hashes')):
            return False
        for s in srcs:
            raw = b['raw'][s]
            if not isinstance(raw, str) or hashlib.sha256(raw.encode('utf-8')).hexdigest() != b['source_hashes'][s]:
                return False
            if b['tokens'][s] != raw.split():
                return False
        end, pos = len(b['raw']['main'].split()), 0
        for slot in b['slots']:
            start, stop = slot['start'], slot['end']
            if type(start) is not int or type(stop) is not int or not pos <= start <= stop <= end:
                return False
            if set(slot['options']) != set(srcs) or any(not isinstance(v, str) for v in slot['options'].values()):
                return False
            pos = stop


        differs = any(b['raw'][s] != b['raw']['main'] for s in srcs[1:])
        if differs:
            if len(b['slots']) != 1:
                return False
            slot = b['slots'][0]
            if slot['start'] != 0 or slot['end'] != end or slot['options'] != b['raw']:
                return False
        elif b['slots']:
            return False
        return all(reconstruct(b, s) == b['raw'][s].split() for s in srcs)
    except (KeyError, TypeError, ValueError, AttributeError):
        return False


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


def is_agreed(b: dict) -> bool:

    if 'mode' in b or 'source_hashes' in b:
        raise ValueError('agree_or_dual_v1 requires the normalized (non rule-safety) block')
    if b['sources'] != ['main', 'alt_whisper']:
        raise ValueError('agree_or_dual_v1 requires exactly the Gipformer and Whisper hypotheses')
    return not b['slots']


def render_agree_or_dual(b: dict, history: bool = False) -> str:
    """Agreed turn: one ensemble transcript (Gipformer surface form, same content as
    Whisper). Disagreement: both raw transcripts, labelled by model, no diff and no
    preferred source. History turns use the same rule."""
    head = '<user_speech turn="history">' if history else '<user_speech>'
    if is_agreed(b):
        lines = [head, b['raw']['main']]
    else:
        lines = [head, f"gipformer: {b['raw']['main']}", f"whisper: {b['raw']['alt_whisper']}"]
    lines.append('</user_speech>')
    return '\n'.join(lines)


def render_json(b: dict) -> dict:
    d = {s: b['raw'][s] for s in b['sources']} if b['slots'] else {'main': b['raw']['main']}
    d['diff'] = [{'id': sl['id'], 'options': [sl['options'][s] for s in b['sources']]} for sl in b['slots']]
    return d
