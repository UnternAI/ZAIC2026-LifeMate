from .models import canonical_bytes, canonical_hash, provider_schema, DecisionGen
from .job_models import JobPacket, NativeTeacherGen, UtteranceGen, UtteranceTripletGen, UtteranceTextGen
from .profiles import Adapter, JobParameterPolicy
from .gates import strict_json
from .job_projection import project_wire_identifiers, PROJECTION_HASH

JOB_GENERATIONS = (NativeTeacherGen, UtteranceGen, UtteranceTripletGen, UtteranceTextGen, DecisionGen)
JOB_PROTOCOL_HASH = canonical_hash({'version':'job_protocol.v3',
    'schemas':[provider_schema(model) for model in JOB_GENERATIONS], 'projection_hash':PROJECTION_HASH})


def resolve_job_profile(ledger, role, arm_id='default'):

    from .job_models import JobRunPlan
    from .profiles import Role
    role = Role(role)
    if not isinstance(ledger.plan,JobRunPlan):
        raise ValueError('job profile routing requires a JobRunPlan')
    matches = [a for a in ledger.plan.profile_assignments if a.role == role and a.arm_id == arm_id]
    if not matches:
        if ledger.plan.profile_assignments or arm_id != 'default':
            raise ValueError('job arm lacks a frozen profile assignment')
        profile = ledger.registry.for_role(role)
    else:
        profiles = [p for p in ledger.registry.profiles if p.profile_id == matches[0].profile_id]
        if len(profiles) != 1:
            raise ValueError('job arm profile is absent from frozen registry')
        profile = profiles[0]
    if role not in profile.permitted_roles or not isinstance(profile.parameters,JobParameterPolicy):
        raise ValueError('job arm profile does not permit this role/protocol')
    return profile
