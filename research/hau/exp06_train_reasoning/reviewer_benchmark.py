from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import fcntl
import json
from pathlib import Path
import random
import re
from generate import AnnotationModal, Budget, prompt_text, wire_call
from prepare import HERE, digest, file_hash, load, save, safe_run, source_pins
from export import audit_response
from validate import check_review

FIXTURES = HERE/'scenarios/reviewer_fixtures.json'
LIMIT = 24


def load_bank(path=FIXTURES):
    bank = load(path)
    if bank.get('eligible_for_training') is not False or len(bank['cases']) != 12:
        raise ValueError('Expected 12 QA-only paired cases')
    keys = set()
    for case in bank['cases']:
        name = case['case_id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+',name) or name in keys:
            raise ValueError('Unsafe or duplicate case ID')
        keys.add(name)
        if set(case['packet']) != {'visible_input','gold_action','terminal_kind'}:
            raise ValueError('Unexpected packet fields')
        candidates = case['candidates']
        if len(candidates)!=2 or {c['variant'] for c in candidates}!={'good','bad'}:
            raise ValueError('Expected good/bad pair')
        for c in candidates:
            if c['expected_verdict'] != ('pass' if c['variant']=='good' else 'flag'):
                raise ValueError('Invalid QA oracle')
    return bank


def payload(case, candidate):

    return {**case['packet'], 'candidate':candidate['candidate']}


class QABudget(Budget):
    def __init__(self,out):
        import threading
        self.out=out; self.path=out/'budget.json'; self.lock=threading.Lock()
        self.value=load(self.path) if self.path.exists() else {'limit':LIMIT,'reserved':[]}
        if self.value['limit']!=LIMIT: raise ValueError('QA budget changed')
    def reserve(self,key):
        with self.lock:
            if key in self.value['reserved']: return
            if len(self.value['reserved'])>=LIMIT: raise RuntimeError('QA request cap reached')
            self.value['reserved'].append(key)
            save(self.path,self.value)


def score(records):
    counts=Counter(); families=defaultdict(Counter)
    for r in records:
        expected=r['expected_verdict']
        counts['total']+=1; counts['oracle_'+expected]+=1
        actual=r.get('verdict')
        outcome=('protocol_failure' if actual not in {'pass','flag'} else
                 'correct' if actual==expected else
                 'false_positive' if expected=='pass' else 'false_negative')
        counts[outcome]+=1
        for family in r['scenario_ids']: families[family][outcome]+=1
    for k in ('correct','false_positive','false_negative','protocol_failure'): counts.setdefault(k,0)
    return {'counts':dict(counts), 'false_positive_rate':counts['false_positive']/counts['oracle_pass'] if counts['oracle_pass'] else None,
            'false_negative_rate':counts['false_negative']/counts['oracle_flag'] if counts['oracle_flag'] else None,
            'accuracy_over_all_requests':counts['correct']/counts['total'] if counts['total'] else None,
            'protocol_failures_reported_separately':True,
            'by_scenario':{k:dict(v) for k,v in sorted(families.items())},
            'eligible_for_training':False,'scope':'reviewer only, invented developer QA, not generator A/B or student evaluation'}
