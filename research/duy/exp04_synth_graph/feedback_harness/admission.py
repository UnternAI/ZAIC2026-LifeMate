from __future__ import annotations
from api_pipeline.store import digest
from .audits import validate_call


def teacher_capture_verifier(ledger, *, approved_collector_hash=None, approved_profile_hash=None):
    if not approved_collector_hash and not approved_profile_hash:
        raise ValueError('an independently approved collector/profile is required')

    def verify(teacher, job, response, capture):
        from .teacher import teacher_dispatch
        if not isinstance(capture, dict) or 'output' not in capture:
            raise ValueError('actual captured model output required')
        exchange=capture.get('exchange', {})
        base_role=f'teacher:{teacher.attempt_id}:{len(teacher.turns)}'
        role=exchange.get('role')
        if role not in {base_role, base_role+':transport_retry:1', base_role+':transport_retry:2'}:
            raise ValueError('capture does not belong to this teacher turn')
        origin=capture.get('origin')
        if origin=='stateless_api_capture' and approved_collector_hash:
            from .explicit_terra import admit_capture
            admitted=admit_capture(ledger,capture,expected_role=role,expected_family=teacher.family_id,
                                   approved_collector_hash=approved_collector_hash)
            actual_model=exchange.get('response',{}).get('model')
        elif origin=='stateless_cli_capture' and approved_profile_hash:
            from .exec_context import admit_capture
            admitted=admit_capture(ledger,capture,expected_role=role,expected_family=teacher.family_id,
                                   approved_profile_hash=approved_profile_hash)
            actual_model=exchange.get('provider_exchange',{}).get('response',{}).get('model')
        else:
            raise ValueError('teacher capture collector is not approved')
        if actual_model!=teacher.model or response.get('model_id')!=actual_model:
            raise ValueError('teacher model identity mismatch')
        result=validate_call(capture,teacher_dispatch(job),capture['output'],response.get('provider_run_id'),{admitted})
        if result['status']!='pass' or admitted!=digest(capture):
            raise ValueError('teacher capture does not bind the current job and response')
        return {**result,'family_id':teacher.family_id,'role':role,'model_id':actual_model}

    return verify
