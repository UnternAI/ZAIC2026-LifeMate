from __future__ import annotations
import copy
import json
from api_pipeline.store import digest
from common.scoring import score_sample


def legacy_audit(record: dict, banned_ids: set[str]) -> dict:
    reasons=[]
    synth=record.get('synth') or {}
    if synth.get('seed') in banned_ids: reasons.append('banned_seed')


    if not record.get('lineage',{}).get('complete'): reasons.append('missing_complete_lineage')
    if synth and not record.get('lineage',{}).get('recipe_hash'): reasons.append('unversioned_legacy_recipe')
    return {'id':record['id'],'passed':not reasons,'reasons':reasons,
            'input_hash':digest(record),'requires_fresh_case':bool(reasons)}


def native_checks(value: dict, record: dict, catalog: dict | None = None) -> dict:
    reasons=[]
    if value.get('source_record_hash')!=digest(record):reasons.append('source_record_mismatch')
    if catalog is None or value.get('source_catalog_hash')!=digest(catalog):reasons.append('source_catalog_mismatch')
    if value.get('raw_calls_equal_executed') is not True: reasons.append('native_calls_differ_from_execution')
    if type(value.get('score')) not in (float,int) or value['score'] != 1: reasons.append('independent_solver_not_exact')
    if value.get('state_hash') != record.get('gold_hash'): reasons.append('final_state_mismatch')
    result=value.get('result') or {}
    if result.get('blocked') or result.get('blocked_calls'): reasons.append('blocked_call')
    if result.get('llm_errors'): reasons.append('llm_error')
    payloads=value.get('payloads') or []
    captured=[]
    if not payloads: reasons.append('missing_native_capture')
    for p in payloads:
        for tc in p['response']['choices'][0]['message'].get('tool_calls') or []:
            if not isinstance(tc.get('function'),dict) or not tc['function'].get('name'):
                reasons.append('malformed_captured_call');continue
            f=tc['function'];args=f.get('arguments') or {}
            captured.append({'name':f['name'].replace('__','.',1),'arguments':json.loads(args) if isinstance(args,str) else args})
        if p['response']['choices'][0].get('finish_reason') not in {'stop','tool_calls'}:
            reasons.append('truncated_native_turn')
    if captured!=value.get('predicted_calls'):reasons.append('captured_calls_differ_from_execution')
    if catalog is not None and 'label' in record:
        actual=score_sample(captured,value.get('state_hash'),record['label']['tool_calls'],record.get('gold_hash'),catalog)
        if actual!=1:reasons.append('recomputed_score_not_exact')
    else:reasons.append('missing_reference_for_recomputed_score')
    if payloads and payloads[-1]['response']['choices'][0]['message'].get('tool_calls'):
        last=payloads[-1]['response']['choices'][0]['message']['tool_calls']


        if len(last)!=1 or last[0].get('function',{}).get('name','').replace('__','.',1)!='sys.ask_missing_info':
            reasons.append('artificial_or_incomplete_stop')
    return {'passed':not reasons,'reasons':sorted(set(reasons)),
            'rollout_hash':digest(value),'record_hash':digest(record)}


def export_rows(record: dict, gates: dict, sequences: list[dict]) -> list[dict]:
    if any(gates.get(k,{}).get('passed') is not True for k in ['native','lineage','multi_hop']):return []
    if not sequences:return []
    for k in ['causal','rendering']:
        items=gates.get(k)
        if not isinstance(items,list) or len(items)!=len(sequences) or any(g.get('passed') is not True for g in items):return []
    certificate=digest({'record_hash':digest(record),'gates':gates})
    rows=[]
    for s in sequences:
        if not s.get('segments') or not s.get('labels') or not s.get('n_loss'):return []
        rows.append({**copy.deepcopy(s),'source_id':record['id'],'training_ready':True,
                     'certificate_hash':certificate,'source_record_hash':digest(record),
                     'variant':'verified_native_multihop_thinking'})
    return rows
