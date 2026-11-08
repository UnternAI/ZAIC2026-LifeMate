from api_pipeline.store import digest

def eligible_examples(records,policy):
    return [r for r in records if r.get('verified')is True and r.get('lineage_ok')is True and r.get('split')==policy.get('split','train')and not r.get('eval_ancestors')]

def select_examples(job,bank,token_count=None):
    examples=[];tokens=0;clusters=set();positive=0;repair=0
    for r in bank:
        if r.get('family_id')==job.get('family_id')or r.get('cluster')in clusters:continue
        isrepair=r.get('kind')=='repair'
        if(isrepair and repair>=1)or(not isrepair and positive>=2):continue
        n=token_count(r)if token_count else r.get('tokens',2049)
        if tokens+n>2048:continue
        examples.append(r);tokens+=n;clusters.add(r.get('cluster'));repair+=int(isrepair);positive+=int(not isrepair)
        if len(examples)==3:break
    return {'examples':examples,'tokens':tokens,'parent_ids':[r['id']for r in examples],'snapshot_hash':digest(examples),'audience':'author_only'}

def update_lesson(previous,evidence):
    status='proposed'
    if any(x.get('counterexample')for x in evidence):status='retired'
    elif len({(x.get('family_id'),x.get('cluster'))for x in evidence if x.get('retested')and not x.get('regression')})>=3:status='confirmed'
    return {**(previous or {}),'status':status,'evidence':evidence,'scope':(previous or {}).get('scope','factory_author_only'),'hash':digest(evidence)}
