import json, re, sys, collections

from whisper_oof_data import TRAIN
from textnorm_frozen import norm, key, align
import asr_post_extra as P

ref, calls = {}, {}

EM = re.compile(r'[\w.\-]+@[\w.\-]+\.[a-z]+')
def gold_emails(a): return set(EM.findall(json.dumps(calls[a], ensure_ascii=False).lower()))
def gold_times(a): return set(re.findall(r'T(\d\d):(\d\d)', json.dumps(calls[a]))) | set(re.findall(r'"(\d\d):(\d\d)"', json.dumps(calls[a])))
def err(r, h): return sum(o[0] != '=' for o in align(norm(r), norm(h), key))
c = collections.Counter(); ex = collections.defaultdict(list)

print(dict(c))
for k, v in ex.items():
    print('==', k, len(v)); [print('  ', x) for x in v[:15]]
