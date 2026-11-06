from __future__ import annotations
import argparse
from pathlib import Path


from .runner import load,checked_inputs,verify_bound_response,execute_queue,SafeModalClient


def reasoning(first):
    m=first.get('metrics',{})
    if m.get('reasoning_availability')!='available':return None
    values=[v for v in m.get('reasoning_fields',{}).values() if isinstance(v,str) and v.strip()]
    return values[0] if values and len(set(values))==1 else None


def audit_summary(key,raw,receipt,counter):
    errors=[];summary=None;tokens=None
    try:
        value=contract.strict_json(raw)
        if not isinstance(value,dict):raise ValueError('response object')
        if value.get('model')!=MODEL:errors.append('model_mismatch')
        choices=value['choices']
        if not isinstance(choices,list) or len(choices)!=1 or not isinstance(choices[0],dict):raise ValueError('single choice')
        choice=choices[0];message=choice['message']
        if not isinstance(message,dict):raise ValueError('message object')
        if choice.get('finish_reason')!='stop':errors.append('abnormal_finish')
        if message.get('tool_calls') or message.get('function_call'):errors.append('actual_tool_calls')
        parsed=contract.strict_json(message['content'])
        if not isinstance(parsed,dict) or set(parsed)!={'summary'} or not isinstance(parsed['summary'],str):raise ValueError('summary shape')
        summary=parsed['summary'];tokens=counter(summary)
        if not summary.strip():errors.append('empty_summary')
        if tokens>=4096:errors.append('summary_not_below4096')
        if contract.CONTROL.search(summary):errors.append('control_markers')
    except (ValueError,KeyError,TypeError,IndexError):errors.append('parse_or_schema')
    return {'status':'failed' if errors else 'confirmed','summary':summary,'summary_tokens':tokens,'protocol_errors':errors,'eligible_for_training':False}


def run(out,client=None,dry_run=True,concurrency=4):
    out=Path(out);counter,tokenizer=contract.candidate_tokenizer()
    if load(out/'manifest.json')['tokenizer']!=tokenizer:raise ValueError('Tokenizer drift')
    plan=prepare_summary(out,counter,tokenizer)

    if load(out/'run_state.json')['stage']=='halted_systemic':raise ValueError('Primary systemic halt')
    if not plan['rows']:return {'planned':0,'network_requests':0}
    return execute_queue(out/'summaries',[{'key':r['key'],'body':r['body']} for r in plan['rows']],client=client,audit=lambda k,r,t:audit_summary(k,r,t,counter),plan_pin=sha(encode(plan)),concurrency=concurrency,dry_run=dry_run)
