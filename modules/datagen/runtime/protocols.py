from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.core import provider_schema
from modules.datagen.contracts.core import DecisionGen
from modules.datagen.contracts.jobs import JobPacket
from modules.datagen.contracts.jobs import NativeTeacherGen
from modules.datagen.contracts.jobs import UtteranceGen
from modules.datagen.contracts.jobs import UtteranceTripletGen
from modules.datagen.contracts.jobs import UtteranceTextGen
from modules.datagen.runtime.profiles import Adapter
from modules.datagen.runtime.profiles import JobParameterPolicy
from modules.datagen.checks.engine import strict_json
from modules.datagen.runtime.rendering.jobs import project_wire_identifiers
from modules.datagen.runtime.rendering.jobs import PROJECTION_HASH

JOB_GENERATIONS = (
    NativeTeacherGen,
    UtteranceGen,
    UtteranceTripletGen,
    UtteranceTextGen,
    DecisionGen,
)
JOB_PROTOCOL_HASH = canonical_hash(
    {
        "version": "job_protocol.v3",
        "schemas": [provider_schema(model) for model in JOB_GENERATIONS],
        "projection_hash": PROJECTION_HASH,
    }
)


def resolve_job_profile(ledger, role, arm_id="default"):

    from modules.datagen.contracts.jobs import JobRunPlan
    from modules.datagen.runtime.profiles import Role

    role = Role(role)
    if not isinstance(ledger.plan, JobRunPlan):
        raise ValueError("job profile routing requires a JobRunPlan")
    matches = [
        a
        for a in ledger.plan.profile_assignments
        if a.role == role and a.arm_id == arm_id
    ]
    if not matches:
        if ledger.plan.profile_assignments or arm_id != "default":
            raise ValueError("job arm lacks a frozen profile assignment")
        profile = ledger.registry.for_role(role)
    else:
        profiles = [
            p for p in ledger.registry.profiles if p.profile_id == matches[0].profile_id
        ]
        if len(profiles) != 1:
            raise ValueError("job arm profile is absent from frozen registry")
        profile = profiles[0]
    if role not in profile.permitted_roles or not isinstance(
        profile.parameters, JobParameterPolicy
    ):
        raise ValueError("job arm profile does not permit this role/protocol")
    return profile
