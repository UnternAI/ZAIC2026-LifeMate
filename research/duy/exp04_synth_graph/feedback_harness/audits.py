from __future__ import annotations
from api_pipeline.store import digest
from .models import receipt
import json
from thinking_quality.causal import AUDIT_INSTRUCTION

def validate_context(proof,expected_messages=None,*,trusted_exports=None):
    if proof.get('context_mode')=='fork':return receipt('fail',['context_fork'])
    if proof.get('origin')=='stateless_cli_capture':
        if proof.get('context_mode')!='fresh'or proof.get('client_capture_complete')is not True or proof.get('capture_scope')!='complete_client_supplied_cli_context':return receipt('unknown',['cli_context_capture_incomplete'])
        if digest(proof.get('messages'))!=proof.get('input_hash')or(expected_messages is not None and proof.get('messages')!=expected_messages):return receipt('fail',['unexpected_cli_model_input'])
        profile=proof.get('profile');exchange=proof.get('exchange',{})
        if not isinstance(profile,dict)or profile.get('profile_version')!='stateless-cli-resolved/v1'or digest(profile)!=proof.get('profile_hash')or proof.get('runtime_run_id')!=exchange.get('provider_run_id'):return receipt('fail',['cli_context_profile_or_identity_mismatch'])


        if digest(proof)not in(trusted_exports or set()):return receipt('unknown',['context_export_not_collector_audited'])
        return receipt('pass',proof_hash=digest(proof),runtime_run_id=proof['runtime_run_id'],capture_scope=proof['capture_scope'],profile_hash=proof['profile_hash'])
    if proof.get('origin')=='stateless_api_capture':
        from .explicit_terra import verify_capture
        try:verify_capture(proof,expected_messages)
        except (ValueError,KeyError,TypeError):return receipt('fail',['stateless_api_capture_invalid'])
        if digest(proof)not in(trusted_exports or set()):return receipt('unknown',['context_export_not_collector_audited'])
        return receipt('pass',proof_hash=digest(proof),runtime_run_id=proof['runtime_run_id'],capture_scope=proof['capture_scope'],collector_profile=proof['collector_profile'])
    required=('messages','standing_inputs','runtime_run_id','input_hash')
    if proof.get('origin')!='runtime_export'or proof.get('context_mode')!='fresh'or proof.get('capture_complete')is not True or proof.get('standing_capture_complete')is not True or any(k not in proof for k in required):return receipt('unknown',['complete_model_visible_context_not_proven'])
    if digest(proof['messages'])!=proof['input_hash']:return receipt('fail',['context_input_hash_mismatch'])
    if expected_messages is not None and proof['messages']!=expected_messages:return receipt('fail',['unexpected_model_visible_input'])
    if digest(proof)not in(trusted_exports or set()):return receipt('unknown',['context_export_not_collector_audited'])
    if not isinstance(proof['standing_inputs'],list)or any(not isinstance(s,dict)or not s.get('content_hash')or s.get('case_specific')is not False for s in proof['standing_inputs']):return receipt('unknown',['standing_context_scope_not_proven'])
    return receipt('pass',proof_hash=digest(proof),runtime_run_id=proof['runtime_run_id'])

def review_dispatch(packet):
    return [{'role':'system','content':AUDIT_INSTRUCTION},{'role':'user','content':json.dumps(packet,ensure_ascii=False,sort_keys=True,separators=(',',':'))}]

def validate_call(proof,messages,output,run_id,trusted_exports):
    check=validate_context(proof,messages,trusted_exports=trusted_exports)
    if check['status']!='pass':return check
    if proof.get('runtime_run_id')!=run_id:return receipt('fail',['runtime_call_identity_mismatch'])
    if 'output'not in proof:return receipt('unknown',['collector_response_missing'])
    if proof['output']!=output:return receipt('fail',['collector_response_mismatch'])
    return receipt('pass',context_hash=digest(proof),output_hash=digest(output),runtime_run_id=run_id)

def validate_review_import(packet,review,runtime_evidence,*,trusted_exports=None):
    if packet.get('input_hash')!=review.get('input_hash'):return receipt('fail',['review_input_hash_mismatch'])
    output={k:review.get(k)for k in ('approved','segments')}
    return validate_call(runtime_evidence,review_dispatch(packet),output,review.get('call_id'),trusted_exports or set())
