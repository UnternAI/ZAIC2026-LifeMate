from __future__ import annotations
import re
from equiv import tn, foreign_token
from term_control import Lexicon, choose_en, spell_check


AUTO_TIERS = ('ctx',)


def _contains(hay, needle):
    return bool(needle) and any(hay[i:i + len(needle)] == needle for i in range(len(hay) - len(needle) + 1))


def latin_proper(raw, opt):
    words = re.findall(r"[\w'-]+", raw or ''); toks = opt.split()
    if not toks: return False
    for i in range(len(words) - len(toks) + 1):
        seg = words[i:i + len(toks)]
        if [tn.key(w.lower()) for w in seg] == [tn.key(t) for t in toks] and all(w.isascii() and w[:1].isupper() for w in seg):
            return True
    return False


def _strings(o, out):
    if isinstance(o, str): out.append(o)
    elif isinstance(o, dict):
        for v in o.values(): _strings(v, out)
    elif isinstance(o, list):
        for v in o: _strings(v, out)
    return out


def evidence_for_item(item):

    import equiv
    ent = lambda ss: [k for k in (equiv.tok_keys(tn.norm(s)) for s in ss) if 0 < len(k) <= 6]
    seen = ent(_strings(item['context'].get('user_profile', {}), [])); ev = {}
    for h in item.get('history', []):
        if h['role'] == 'user': ev[h['audio']] = list(seen)
        else: seen += ent(_strings([c.get('arguments') for c in h.get('tool_calls', [])], []) + _strings(h.get('tool_results', []), []))
    ev[item['audio']] = list(seen)
    return ev


def ctx_terms(evidence):
    return {k for e in evidence for k in e if foreign_token(k)}


def pick_slot(m, w, evidence, raw_wh, lex, ctx):
    if not w or (set(m.split()) | set(w.split())) & PROTECT: return None
    wk, mk = [tn.key(t) for t in w.split()], [tn.key(t) for t in m.split()]
    content = [t for t in w.split() if t not in STOP and len(t) >= 3]
    main_ev = bool(mk) and any(_contains(e, mk) for e in evidence)
    if content and any(_contains(e, wk) for e in evidence) and not main_ev: return 'R-B'
    if main_ev: return None
    if latin_proper(raw_wh, w) and any(foreign_token(t) for t in w.split()): return 'R-C'
    if choose_en(m, w, lex, ctx, PROTECT, gated=True): return 'R-C3'
    return None


def lang_tags(b, evidence=(), lex: Lexicon | None = None):

    from lang_tag import tag, summary, get_lm
    lex = lex or Lexicon({}, {}, {}); ctx = ctx_terms(evidence); lm = get_lm(lex); out = {}
    for s_ in b['sources']:
        other = b['tokens']['main'] if s_ != 'main' else (b['tokens'].get('alt_whisper') or None)
        tg = tag(b['tokens'][s_], lm, ctx, other)
        out[s_] = dict(tags=[(t, lab, cand) for t, lab, cand, _ in tg], en_vi=summary(tg)[1])
    return out
