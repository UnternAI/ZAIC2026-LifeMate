from __future__ import annotations

import argparse
import collections
import datetime as dt
import functools
import hashlib
import json
import math
import random
import re
from pathlib import Path

if __package__:
    from . import check_thinking_v3 as v1
else:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from agent_arch import check_thinking_v3 as v1

ROOT = v1.ROOT


NW = '|'.join(sorted(NUMBER_WORDS, key=len, reverse=True))
NP = r'(?:\d+(?:[.,]\d+)*|' + NW + r')(?:\s+(?:' + NW + r'))*'
ENTITY_ID = re.compile(r'(?<!\w)[a-zA-Z]+(?:_[a-zA-Z0-9]+)*_\d+[a-zA-Z0-9_]*(?!\w)')


def id_lexicon(messages):
    ids = set()
    def collect(obj):
        if isinstance(obj, dict):
            for k, val in obj.items():
                if isinstance(val, str) and (k == 'id' or k.endswith('_id') or k.endswith('_code')):
                    ids.add(val)
                collect(val)
        elif isinstance(obj, list):
            for v in obj:
                collect(v)
    for m in messages:
        doc = v1.parse_json_content(m)
        if isinstance(doc, dict):
            collect({k:v for k,v in doc.items() if k!='allowed_tool_schemas'})
    return ids


def evidence_pool(messages, lexicon):
    ctx=v1.context(messages)


    ground = ctx['spoken']+'\n'+v1.js([e.get('result') for e in ctx['results']])
    tokens=list(value_tokens(ground,lexicon,ctx['current_time']))
    return ctx,ground,tokens


def profile(rows):
    sentence=v1.sentence_profile(rows)
    whole=collections.Counter('\n'.join(v1.normalized_sentence(s) for s in v1.sentences(r.get('reasoning',''))) for r in rows)
    return sentence,whole


def packets(scores,rows,seed,passing=False):
    lookup={r['id']:r for r in rows};out=[]
    gates=['PASS'] if passing else [f'T{i}' for i in range(1,10)]
    for gate in gates:
        pool=sorted([r for r in scores['turns'] if r['all_pass']] if passing else
                    [r for r in scores['turns'] if not r['gates'][gate]['pass']],key=lambda r:r['id'])
        for i,s in enumerate(random.Random(seed).sample(pool,min(30,len(pool)))):
            out.append({'review_id':f'{gate}-{i+1:02}','gate':gate,'row_id':s['id'],'seed':seed,
                        'flag':{'all_pass':True} if passing else s['gates'][gate],'row':lookup[s['id']]})
    return out


def write_jsonl(path,records):
    path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in records),encoding='utf-8')


if __name__=='__main__':
    main()
