import hashlib
import json
from collections import Counter
from chain import OUT, BASE, runner, prepare, export


report=json.loads((OUT/'report.json').read_text())
assert report['status']=='completed'

assert {(r['key'],r['attempt']) for r in rows}=={(r['key'],r['attempt']) for r in ledger}
hashes={};hist=Counter()
for key,req in reqs.items():
    body=prepare(req,runner.wire_body(req['body'],True),rows)
    hashes[key]=hashlib.sha256(json.dumps(body,ensure_ascii=False).encode()).hexdigest()
    assistants=[m for m in body['messages'] if m['role']=='assistant']
    hist['steps_with_prior_history']+=bool(assistants)
    hist['steps_with_injected_reasoning']+=any(m['reasoning_content'] for m in assistants)
    hist['injected_history_slots']+=sum(bool(m['reasoning_content']) for m in assistants)
    hist['empty_history_slots']+=sum(not m['reasoning_content'] for m in assistants)
assert all(hashes[r['key']]==r['body_sha256'] for r in ledger)
old=json.loads((BASE/'report.json').read_text())


report['wire_audit']={'all_dispatch_hashes_match':True,'attempts':len(ledger),**hist}
report['api_errors']=dict(Counter(r['error'] for r in rows if r['error']))
assert report['combined_cost_usd']<2
runner.dump(OUT/'report.json',report)
export(OUT,prefix='tri_exp68')
