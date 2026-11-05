from __future__ import annotations
import argparse
import fcntl
from collections import Counter
import html
import json
import math
from pathlib import Path
from prepare import digest, file_hash, load, save, safe_run, verify_run
from validate import check_candidate, check_review
from generate import strict_json


def check_request_capabilities(request, profile):
    if any(k in request for k in ('previous_response_id', 'conversation_id')):
        raise ValueError('Unexpected conversation capability')
    if any(k in request for k in ('tools', 'tool_choice')):
        adapter = profile.get('adapter')
        if adapter == 'exp06-blind-reviewer/v2.2':
            from reviewer_v2 import disabled_review_tools
            allowed = request.get('tools') == disabled_review_tools()
        else:
            allowed = adapter == 'exp06-blind-reviewer/v2.1' and request.get('tools') == []
        if not allowed or request.get('tool_choice') != 'none':
            raise ValueError('Unexpected tool capability')


def audit_response(out, key, payload, receipt):
    raw = out/'raw'/key
    request, response, transport = (load(raw/n) for n in ('request.json','response.json','transport.json'))
    if file_hash(raw/'request.json') != transport['request_sha256'] or file_hash(raw/'response.json') != transport.get('response_sha256'):
        raise ValueError('Wire hash mismatch')
    if transport['delivery'] != 'confirmed': raise ValueError('Unconfirmed response')
    messages = request['messages']
    if len(messages) != 2 or [m['role'] for m in messages] != ['system','user']:
        raise ValueError('Unexpected conversation state')
    if strict_json(messages[1]['content']) != payload: raise ValueError('Caller context mismatch')
    if digest(messages[0]['content']) != transport['profile']['system_sha256']: raise ValueError('System prompt mismatch')
    check_request_capabilities(request, transport['profile'])
    if response['model'] != request['model'] or response['choices'][0]['finish_reason'] != 'stop':
        raise ValueError('Invalid model/finish reason')
    message = response['choices'][0]['message']
    if message.get('tool_calls') or message.get('function_call'):
        raise ValueError('Unexpected returned tool call')
    for k in ('request_sha256','response_sha256','routing_session_id'):
        if receipt[k] != transport[k]: raise ValueError('Receipt binding mismatch')
    if file_hash(raw/'reasoning.txt') != receipt['reasoning_sha256']: raise ValueError('Reasoning changed')
    if file_hash(raw/'reasoning.json') != receipt['reasoning_receipt_sha256']: raise ValueError('Reasoning receipt changed')
    return strict_json(response['choices'][0]['message']['content'])


def percentile(values,p):
    return sorted(values)[max(0,math.ceil(len(values)*p)-1)] if values else None


def run(out):
    out = safe_run(out)
    with (out/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _run_locked(out)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',type=Path,required=True)
    print(json.dumps(run(ap.parse_args().out),ensure_ascii=False))
