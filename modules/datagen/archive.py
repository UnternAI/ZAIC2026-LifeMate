from __future__ import annotations
import os
from pathlib import Path
import shutil
import sqlite3
from typing import Literal
from uuid import uuid4
from .models import (ArtifactRef, Contract, Digest, ReleaseManifest, SolverAttempt,
    AgentError, canonical_bytes, canonical_hash, parse_record)
from .render import SFTRow, HistoryProjectionProof, canonical_bytes, canonical_hash
from .gates import strict_json, AuditReceipts, GateCriteria
from .registry_models import (PreparedRequest, ProfiledAgentCallRecord, StudentCaptureRecord,
    RegistryInputTokenBound, RegistryDispatchReceipt, RegistryRunPlan, RequestProvenance,
    parse_dispatch_receipt, parse_run_plan)
from .profiles import RoleModelRegistry
from .job_models import JobRunPlan, JobCandidateRecord
from .job_runtime_models import CandidateDispositionRecord


class _Stage(Contract):
    stage: str
    slot_id: str
    run_id: str
    recipe_hash: Digest
    case_hash: Digest | None
    attempt_hash: Digest | None
    proposal: str | None
    reason: str | None
    previous: ArtifactRef | None

class _EpisodeVerification(Contract):
    type: Literal['l3_episode_verification']
    case_hash: Digest
    attempt_hash: Digest
    audit_run_id: str
    audit: AuditReceipts
    criteria: GateCriteria

class _CompatibilityIndex(Contract):
    type: Literal['l3_student_compatibility']
    attempt_id: str
    episode_hash: Digest
    binding: ArtifactRef | None
    report: ArtifactRef | None
    reason_codes: tuple[str,...]

class _GateCheck(Contract):
    name: str
    status: Literal['pass','fail','unknown']
    reason: str
    input_hash: Digest
    criteria_hash: Digest
    checker_hash: Digest
    evidence_refs: tuple[ArtifactRef,...]

class _Checkpoint(Contract):
    schema_version: Literal['1']
    record_type: Literal['runtime_checkpoint']
    stage: Literal['attempt_started','decision_committed','result_captured','terminal']
    attempt: SolverAttempt


class RunArchive:


    def _control(self,raw,ref):
        try:value=strict_json(raw)
        except ValueError:return
        if not isinstance(value,dict):return
        from .runtime import Observation,ReferenceReceipt
        from .gates import SemanticReviewReceipt,CausalReviewReceipt
        from .graphs import PreflightReceipt,RepairAdmission
        from .feedback import PairRepairInvalidation
        from .student import CompatibilityReport,RawStudentOutput
        if value.get('type')=='l3_episode_verification':self._walk(_EpisodeVerification.model_validate(value))
        elif value.get('type')=='l3_student_compatibility':self._walk(_CompatibilityIndex.model_validate(value))
        elif value.get('record_type')=='runtime_checkpoint':self._walk(_Checkpoint.model_validate(value))
        elif value.get('record_type') in {'agent_call','student_capture','case','attempt','audit','disposition','release','job_candidate','candidate_disposition'}:
            self._walk(parse_record(raw))
        elif value.get('purpose')=='reference_evaluation' and 'observations' in value:self._walk(ReferenceReceipt.model_validate(value))
        elif {'call_id','executed','raw_result_ref','state_transition'}<=value.keys():
            self._walk(Observation.model_validate({**value,'receipt_ref':ref}))
        elif {'role','scope','verdict','projection_ref','raw_ref'}<=value.keys():
            model=CausalReviewReceipt if value['role']=='causal_reviewer' else SemanticReviewReceipt
            self._walk(model.model_validate({**value,'receipt_ref':ref}))
        elif {'audit_run_id','reference_ref','semantic','criteria_hash'}<=value.keys():
            self._walk(PreflightReceipt.model_validate({**value,'receipt_ref':ref}))
        elif {'stage','slot_id','previous','recipe_hash'}<=value.keys():self._walk(_Stage.model_validate(value))
        elif {'name','status','checker_hash','evidence_refs'}<=value.keys():self._walk(_GateCheck.model_validate(value))
        elif {'before_case_hash','after_case_hash','authority_audit_id'}<=value.keys():self._walk(RepairAdmission.model_validate(value))
        elif value.get('kind')=='pair_repair_invalidation':self._walk(PairRepairInvalidation.model_validate(value))
        elif {'student_compatible','live_certified','receipts'}<=value.keys():self._walk(CompatibilityReport.model_validate(value))
        elif {'binding_hash','expected','captured','parsed_hash','raw_hash','bound','strict_equal','valid'}==value.keys():
            self._walk(RawStudentOutput.model_validate(value['captured']))
        elif {'selection','report','dispositions','attempts','audits','dispatches','calls','budget'}==value.keys():self._batch(value)
        elif {'method','input_tokens','request_hash','output_schema_hash','recipe_hash','model_hash','tokenizer_hash','evidence_refs'}==value.keys():
            from .ledger import InputTokenBound
            self._walk(InputTokenBound.model_validate(value))
        elif {'entries','split_hash'}==value.keys():
            from .sources import SourceManifest
            self._walk(SourceManifest.model_validate(value))

    def _batch(self,value):
        if set(value)!={'selection','report','dispositions','attempts','audits','dispatches','calls','budget'}:
            raise ValueError('unsupported batch envelope')
        for key in ('dispositions','attempts','audits','calls'):
            for payload in value[key]:self._walk(parse_record(canonical_bytes(payload)))
        for payload in value['dispatches']:self._walk(parse_dispatch_receipt(canonical_bytes(payload)))
        for ref in value['budget'].get('halt_evidence_refs',()):self._retain(ArtifactRef.model_validate(ref),'opaque')


    def releases(self):return tuple(r for r in self.records if isinstance(r,ReleaseManifest))
    def audit(self):
        self._closure()
        dispositions={r.slot_id:r for r in self.records if r.record_type in {'disposition','candidate_disposition'}}
        counts={k:sum(r.disposition==k for r in dispositions.values()) for k in ('accepted','rejected','blocked_infra','unsent')}
        counts['unsent']+=len(set(self.plan.planned_slot_ids)-set(dispositions))
        for release in self.releases():self.complete_release(release)
        if isinstance(self.plan,JobRunPlan):
            self._candidate_membership(dispositions)
        return {'run_id':self.plan.run_id,'recipe_hash':self.plan.recipe.digest(),'planned':len(self.plan.planned_slot_ids),
            **counts,'records':len(self.records),'materialized_releases':len(self.releases()),
            'candidate_records':sum(isinstance(r,JobCandidateRecord) for r in self.records),
            'audit_scope':('candidate archive integrity; not AES episode verification or SFT release'
                if isinstance(self.plan,JobRunPlan) else
                'immutable archive integrity and complete materialized release membership; no new live certification')}
