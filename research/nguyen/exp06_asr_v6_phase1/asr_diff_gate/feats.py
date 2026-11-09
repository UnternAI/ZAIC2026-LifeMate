import sys, json, re, math, unicodedata
from collections import Counter, defaultdict

from user_speech import tn
from whisper_oof_data import TRAIN, load_groups


def lev(a,b):
    d=list(range(len(b)+1))
    for i,ca in enumerate(a,1):
        p,d[0]=d[0],i
        for j,cb in enumerate(b,1):
            p,d[j]=d[j],min(d[j]+1,d[j-1]+1,p+(ca!=cb))
    return d[-1]

class LM:
    def __init__(s, sents):
        s.u=Counter(); s.b=Counter(); s.t=Counter(); s.cb=Counter(); s.ct=Counter()
        for w in sents:
            w=['<s>','<s>']+w+['</s>']
            for i in range(2,len(w)):
                s.u[w[i]]+=1; s.b[(w[i-1],w[i])]+=1; s.t[(w[i-2],w[i-1],w[i])]+=1
                s.cb[w[i-1]]+=1; s.ct[(w[i-2],w[i-1])]+=1
        s.N=sum(s.u.values()); s.V=len(s.u)+1
    def lp(s, w):
        w=['<s>','<s>']+w+['</s>']; tot=0
        for i in range(2,len(w)):
            pu=(s.u[w[i]]+0.1)/(s.N+0.1*s.V)
            pb=s.b[(w[i-1],w[i])]/s.cb[w[i-1]] if s.cb[w[i-1]] else 0
            pt=s.t[(w[i-2],w[i-1],w[i])]/s.ct[(w[i-2],w[i-1])] if s.ct[(w[i-2],w[i-1])] else 0
            tot+=math.log(0.6*pt+0.3*pb+0.1*pu)
        return tot


def feat(r, main_tokens, lm, vocab):
    m,w=r['m'],r['w']; mt,wt=m.split(),w.split()
    s,e=r['start'],r['end']
    sm=main_tokens; sa=sm[:s]+wt+sm[e:]
    d=(lm.lp(sa)-lm.lp(sm))
    oov=lambda ts: sum(t not in vocab for t in ts)/max(1,len(ts))
    sim=lev(deacc(m),deacc(w))/max(1,len(m),len(w))
    return [1.0, d/5, float(r['ev_alt'] and not r['ev_main']), float(r['ev_main']), float(r['latin']),
            float(r['foreign_w']), float(r['foreign_m']), float(r['protect']), len(mt)/3, len(wt)/3,
            oov(mt), oov(wt), float(not mt), float(not wt), sim, float(deacc(m)==deacc(w))]
