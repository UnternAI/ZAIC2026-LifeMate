from .models import receipt

def route_feedback(f,history,budgets):
    signature=f.get('issue_fingerprint');hashes=[]
    for h in history:
        value=h.get('case_hash')
        if value and (not hashes or hashes[-1]!=value):hashes.append(value)
    action='park';owner=f.get('owner','executor');gate=f.get('gate');code=f.get('code','')
    repeated=signature and sum(h.get('issue_fingerprint')==signature for h in history)>=2
    cycle=f.get('case_hash')in hashes[:-1]if len(hashes)>1 else False
    if repeated or cycle:return {'action':'park','owner':owner,'reason':'repeat_without_new_evidence_or_cycle'}
    if gate=='SPLIT':action='quarantine'
    elif gate=='HOPS'and code=='depth_metadata':action='relabel';owner='author'
    elif gate=='CAUSAL'and any(x in code for x in ('context','receipt','isolation','fork')):
        action='reissue_audit'if budgets.get('audit_submissions',0)<2 else 'park';owner='reviewer'
    elif gate=='RENDER':action='blocked_infra';owner='executor'
    elif gate=='CASE_SEMANTICS'and f.get('status')=='unknown':action='collect_audit';owner='reviewer'
    elif gate=='CASE_SEMANTICS':action='new_case_version'if budgets.get('author_versions',1)<3 else 'park';owner='author'
    elif gate in {'EXEC_MATCH','TOKEN','STOP_COVERAGE','CAUSAL'}:
        action='new_teacher_attempt'if budgets.get('teacher_solves',0)<2 and budgets.get('native_solves',0)<2 else 'hard_backlog';owner='teacher'
    return {'action':action,'owner':owner,'retest_checks':[gate],'preserve_trace':True}

def progress(before,after):
    old=set(before.get('blockers',[]));new=set(after.get('blockers',[]));resolved=old-new
    improved=not(new-old)and bool(after.get('retest_receipt'))and(bool(resolved)or(after.get('Q')is not None and before.get('Q')is not None and after['Q']>before['Q']))
    return {'improved':improved,'regression':bool(new-old),'resolved':sorted(resolved),'new_blockers':sorted(new-old)}

def invalidate(changed_hashes,receipt_dependencies):
    bad=set();changed=set(changed_hashes)
    while True:
        fresh={k for k,v in receipt_dependencies.items()if set(v)&changed}-bad
        if not fresh:return bad
        bad|=fresh;changed|=fresh
