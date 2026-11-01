from __future__ import annotations
import math
from api_pipeline.store import digest

def fingerprint(features):

    shape={'calls':features.get('calls',[]),'edges':features.get('edges',[]),'schema_shape':features.get('schema_shape',{}),'behavior':features.get('behavior')}
    return {'structural':digest(shape),'semantic':digest(features),'lineage_family':features.get('family_id')}

def allocate(cells,slots,seed=0):
    counts={c['cell']:0 for c in cells};out=[]
    for _ in range(slots):
        choices=[]
        for c in cells:
            deficit=max(0,c.get('target',0)-c.get('verified',0)-c.get('reserved',0)-counts[c['cell']])
            if not deficit or c.get('eligible',True)is not True:continue
            n=c.get('student_n',0);err=(c.get('student_errors',0)+1)/(n+2)if n else 0
            score=(deficit+err+c.get('novelty_bonus',0)+c.get('uncertainty_bonus',0))/(max(.01,c.get('estimated_cost',1))*(1+c.get('family_oversupply',0)))
            choices.append((score,digest([seed,c['cell']]),c))
        if not choices:break
        _,_,c=max(choices,key=lambda x:(x[0],x[1]));counts[c['cell']]+=1;out.append({**c,'allocation_reason':'deficit + measured student error; reservations included'})
    return out

def coverage_projection(events,recipe):
    cells={};latest={};reservations={}
    for e in events:
        p=e['payload'];cell=p.get('cell')
        if not cell:continue
        c=cells.setdefault(cell,{'cell':cell,'families':set(),'verified':0,'reserved':0,'student_errors':0,'student_n':0})
        c['families'].add(e['family_id'])
        if e['type']=='reserved':reservations[p['reservation_id']]=(cell,True)
        if e['type']=='lease_reconciled':reservations[p['reservation_id']]=(cell,False)
        if e['type']=='evaluated':latest[p.get('case_hash',e['family_id'])]=(cell,bool(p.get('episode_verified')))
        if e['type']=='student_evaluated'and p.get('score')is not None:c['student_n']+=1;c['student_errors']+=int(p['score']<1)
    for cell,live in reservations.values():cells[cell]['reserved']+=int(live)
    for cell,verified in latest.values():cells[cell]['verified']+=int(verified)
    return [{**c,'families':sorted(c['families']),'target':recipe.get('targets',{}).get(k,0)}for k,c in cells.items()]
