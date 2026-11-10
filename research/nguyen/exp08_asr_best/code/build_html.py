import json, sys, html, difflib
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[2]

from user_speech import tn
from sem_norm import sem_tokens
import equiv
R = json.load(open(HERE / 'errors.json', encoding='utf-8'))
dur = json.load(open(HERE / 'dur.json'))['dur']


for r in R:
    r['e_oracle'] = min(r['e_oracle'], r['e_pipe'])
    for k in ('pipe', 'gip', 'whisper'): r['m_' + k] = mark(r['ref'], r[k])

def agg(rows):
    c, e, o = Counter(), Counter(), Counter()
    for r in rows: c[r['cause']] += 1; e[r['cause']] += r['e_pipe']; o[r['cause']] += r['e_oracle']
    return {k: dict(n=c[k], e=e[k], o=o[k]) for k in CA}
fair = [r for r in R if r['fair']]
crit = {}

src = Counter(g['text_source'] for g in gold.values()); srce = Counter(r['src'] for r in R)
words = Counter(); errs = Counter()
for g in gold.values(): words[g['text_source']] += len(sem_tokens(g['text']))
for r in R: errs[r['src']] += r['e_pipe']
bydur = []
E = {r['audio']: r for r in R}


cats = Counter()

S = dict(n_all=len(gold), n_fair=sum(g['text_source'] != 'v3_asr' for g in gold.values()), bad_all=len(R), bad_fair=len(fair),
         e_all=sum(r['e_pipe'] for r in R), e_fair=sum(r['e_pipe'] for r in fair), o_fair=sum(r['e_oracle'] for r in fair),
         o_all=sum(r['e_oracle'] for r in R), cause_all=agg(R), cause_fair=agg(fair), crit=crit,
         src=[dict(s=s, n=src[s], bad=srce[s], wer=round(100 * errs[s] / words[s], 1), avg=round(words[s] / src[s], 1)) for s in src],
         dur=bydur, pairs=pairs.most_common(24), cats=cats.most_common(), CA=CA)

data = json.dumps(dict(S=S, rows=[{k: r[k] for k in keep} for r in R]), ensure_ascii=False, separators=(',', ':')).replace('</', '<\\/')
tpl = (HERE / 'template.html').read_text(encoding='utf-8')

out.write_text(tpl.replace('/*__DATA__*/null', data), encoding='utf-8');
