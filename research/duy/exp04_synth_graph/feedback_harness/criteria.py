from __future__ import annotations
import math
from api_pipeline.store import digest
from .models import GATES,WEIGHTS

def score_quality(levels,criteria=None):
    if any(k not in WEIGHTS or (v is not None and(type(v)is not int or not 0<=v<=4))for k,v in levels.items()):raise ValueError('invalid quality dimension')
    rated=sum(w for k,w in WEIGHTS.items()if levels.get(k)is not None)
    return {'Q':sum(w*levels[k]/4 for k,w in WEIGHTS.items())if rated==100 else None,'rated_weight':rated,'levels':dict(levels)}

def episode_eligible(gates,*,score,source):
    return source in {'muse_teacher','terra_teacher'} and type(score)in(int,float)and math.isfinite(score)and score==1 and all(gates.get(k,{}).get('status')=='pass' and gates[k].get('receipt_hash')for k in GATES)

def feedback_from_receipt(r,scope,criteria):
    if r.get('status')=='pass':return []
    gate=r['gate'];owner='executor'if gate in {'RENDER','TOKEN','EXEC_MATCH','STOP_COVERAGE'}else('author'if gate=='CASE_SEMANTICS'else 'reviewer')
    return [{'criterion_id':gate,'criterion_version':criteria['criteria_version'],'gate':gate,'status':r.get('status'),'code':code,'observed':code,'expected':gate+' pass with bound receipt',
        'evidence_refs':[r.get('receipt_hash')],'owner':owner,'allowed_change_scope':'new attempt/case or checker; never edit captured trace',
        'preserve_invariants':['split','intent','raw_trace','criteria'],'retest_checks':[gate],
        'score_before':None,'score_after':None,**scope,
        'issue_fingerprint':digest([criteria['criteria_version'],gate,code,scope.get('family_id')])}for code in r.get('reasons')or ['missing_receipt']]
