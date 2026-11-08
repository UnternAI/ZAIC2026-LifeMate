from __future__ import annotations
import copy
import json
from api_pipeline.store import digest


def extract_turn(request:dict,response:dict,index:int)->dict:
    choice=response['choices'][0]
    if choice.get('finish_reason') not in {'stop','tool_calls'}:
        raise ValueError('native_response_not_complete')
    message=copy.deepcopy(choice['message'])
    fields=[(k,message.get(k)) for k in ['reasoning','reasoning_content']]
    found=[(k,v) for k,v in fields if isinstance(v,str) and v.strip()]
    if len({v.strip() for _,v in found})>1:raise ValueError('native_reasoning_conflict')
    calls=[]
    for call in message.get('tool_calls') or []:
        f=call['function'];args=f.get('arguments') or {}
        args=json.loads(args) if isinstance(args,str) else args
        if not isinstance(args,dict):raise ValueError('native_arguments_not_object')
        calls.append({'name':f['name'].replace('__','.',1),'arguments':args})
    if calls and not found:raise ValueError('native_decision_missing_thinking')
    source,text=found[0] if found else ('missing','')
    return {'turn_id':index,'prefix':copy.deepcopy(request['messages']),'tools':copy.deepcopy(request.get('tools',[])),
            'input_prefix_hash':digest(request['messages']),'response_message':message,
            'reasoning':{'kind':'exposed_reasoning' if found else 'missing','text':text,'source_field':source,'status':'complete'},
            'tool_calls':calls,'tool_results':[],'native_call_ids':[c['id'] for c in message.get('tool_calls') or []],
            'finish_reason':choice['finish_reason'],'request_hash':digest(request),'response_hash':digest(response)}


def attach_results(turns:list[dict],messages:list[dict])->list[dict]:
    results={}
    for m in messages:
        if m.get('role')=='tool':
            key=m['tool_call_id']
            if key in results:raise ValueError('duplicate_tool_result_id')
            value=m.get('content','')
            results[key]=json.loads(value) if isinstance(value,str) else copy.deepcopy(value)
    out=copy.deepcopy(turns)
    for t in out:
        try:t['tool_results']=[results[i] for i in t['native_call_ids']]
        except KeyError:raise ValueError('missing_actual_tool_result') from None
    return out
