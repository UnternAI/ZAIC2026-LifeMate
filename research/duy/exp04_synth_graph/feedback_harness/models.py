from __future__ import annotations
import json
from datetime import datetime, timezone
from api_pipeline.store import digest

GATES=('CASE_SEMANTICS','SPLIT','EXEC_MATCH','STOP_COVERAGE','CAUSAL','TOKEN','HOPS','RENDER')
WEIGHTS={'intent_reference':25,'causal_binding':25,'decision_completion':20,'dependency_truth':10,'language_realism':10,'structural_diversity':10}

def now():return datetime.now(timezone.utc).isoformat()

def canonical(value):
    return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

def receipt(status,reasons=(),**evidence):
    if status not in {'pass','fail','unknown'}:raise ValueError('invalid gate status')
    r={'status':status,'reasons':list(reasons),**evidence}
    return {**r,'receipt_hash':digest(r)}
