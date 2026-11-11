from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from decimal import Decimal
from datetime import datetime, timezone
import fcntl
import json
import stat
import os
from pathlib import Path
import sqlite3
import threading
from typing import Annotated, Callable, Literal
from uuid import uuid4

from pydantic import Field, field_validator, model_validator

from .models import (AgentCallRecord, AgentError, ArtifactRef, AttemptRecord, AuditRecord,
    CaseRecord, Contract, Delivery, Digest, DispatchReceipt, DispositionRecord, Nonempty,
    PersistenceRecord, ReleaseManifest, RunPlan, SolverAttempt, canonical_bytes, canonical_hash, parse_record)

from .profiles import RoleModelRegistry, EvidenceVerificationError
from .job_models import JobRunPlan, JobCandidateRecord
from .job_runtime_models import CandidateDispositionRecord
from .registry_models import (RegistryRunPlan, RegistryDispatchReceipt, RegistryInputTokenBound,
    PreparedRequest, RequestProvenance, ProfiledAgentCallRecord, StudentCaptureRecord,
    parse_run_plan, parse_dispatch_receipt, record_identity)


class LedgerError(ValueError):
    pass


class ControllerBusy(LedgerError):
    pass


class RecipeMismatch(LedgerError):
    pass


class BudgetExceeded(LedgerError):
    pass


class PolicyRequired(LedgerError):
    pass


class PreparationIdentity(Contract):
    schema_version: Literal['1']
    configuration_hash: Digest
    inputs_hash: Digest
    suite_hash: Digest
    implementation_hash: Digest
    runtime_hash: Digest
    data_root_hash: Digest
    exclusions_hash: Digest
    source_ids: tuple[Nonempty, ...]

    @field_validator('source_ids', mode='before')
    @classmethod
    def safe_sources(cls, values):
        from .official_train import validate_train_source_id
        if isinstance(values, (list, tuple)):
            for value in values:validate_train_source_id(value)
        return values

    @model_validator(mode='after')
    def safe_unique_sources(self):
        if len(set(self.source_ids)) != len(self.source_ids):
            raise ValueError('preparation TRAIN source IDs must be unique')
        return self

    def digest(self):return canonical_hash(self)


class PreparedBundle(Contract):
    schema_version: Literal['1']
    identity: PreparationIdentity
    payload: ArtifactRef
    capture_refs: tuple[ArtifactRef, ...]

    def digest(self):return canonical_hash(self)


class PreparationCaptureEnvelope(Contract):
    schema_version: Literal['1']
    preparation_identity: PreparationIdentity
    source_id: Nonempty
    snapshot_ref: ArtifactRef
    expected_ref: ArtifactRef


class PreparationAuthority(Contract):
    schema_version: Literal['1']
    bundle_ref: ArtifactRef
    expected_final_plan_ref: ArtifactRef


def _preparation_path(root):
    root = Path(root)
    if not root.is_absolute():root = Path.cwd()/root

    for component in (*reversed(root.parents), root):
        if component.is_symlink():
            raise LedgerError('preparation root/components must not be symlinks')
    return Path(os.path.abspath(root))


def _preparation_anchor(root):

    root = _preparation_path(root)
    info = root.stat()
    if (not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o700):
        raise LedgerError('preparation root must be private 0700 and owned by effective UID')
    return canonical_bytes(dict(path=str(root), device=info.st_dev, inode=info.st_ino, uid=info.st_uid))


def _preparation_meta(controller, key):
    row = controller._conn.execute('SELECT value FROM metadata WHERE key=?', ('preparation.'+key,)).fetchone()
    if row is None:raise LedgerError('preparation metadata missing: '+key)
    return row['value']


def _preparation_model(controller, model, raw):
    value = model.model_validate_json(raw)
    if canonical_bytes(value) != raw:
        raise LedgerError('preparation bytes must be exact canonical contracts')
    return value


def _preparation_capture(controller, identity, source_id, ref):

    from .official_train import ExpectedTrainCapture, OfficialTrainStateOwner
    from .train_asr import OfficialTrainSnapshot
    envelope = _preparation_model(controller, PreparationCaptureEnvelope, controller.read_artifact(ref))
    if envelope.preparation_identity != identity or envelope.source_id != source_id or source_id not in identity.source_ids:
        raise LedgerError('preparation capture scope differs')
    raw = controller.read_artifact(envelope.expected_ref)
    expected = ExpectedTrainCapture(**json.loads(raw))
    if canonical_bytes(asdict(expected)) != raw:
        raise LedgerError('expected TRAIN capture bytes differ')
    snapshot = _preparation_model(controller, OfficialTrainSnapshot, controller.read_artifact(envelope.snapshot_ref))
    state = controller.read_artifact(snapshot.state_ref)
    receipt = controller.read_artifact(snapshot.api_receipt_ref)
    if (expected.source_id != source_id or snapshot.source_id != source_id
            or expected.producer_identity != OfficialTrainStateOwner.identity
            or snapshot.producer_identity != expected.producer_identity
            or snapshot.environment_id != expected.environment_id
            or expected.runtime_identity != identity.runtime_hash
            or expected.exclusions_hash != identity.exclusions_hash
            or expected.data_root_identity != identity.data_root_hash
            or canonical_hash(snapshot) != expected.snapshot_sha256
            or canonical_hash(state) != expected.state_sha256
            or canonical_hash(receipt) != expected.api_receipt_sha256):
        raise LedgerError('retained TRAIN snapshot/expectation binding differs')
    return envelope, snapshot, expected


class Pricing(Contract):

    model: Nonempty
    input_per_token: Annotated[Decimal, Field(gt=0)]
    output_per_token: Annotated[Decimal, Field(gt=0)]
    evidence: Nonempty


class InputTokenBound(Contract):

    method: Literal['pinned_tokenizer', 'certified_model_input_cap']
    input_tokens: Annotated[int, Field(gt=0)]
    request_hash: Digest
    output_schema_hash: Digest
    recipe_hash: Digest
    model_hash: Digest
    tokenizer_hash: Digest
    evidence_refs: Annotated[tuple[ArtifactRef, ...], Field(min_length=1)]


Reservation = DispatchReceipt


class BudgetSnapshot(Contract):
    charged_requests: int
    dispatch_starts: int
    captured_responses: int
    spent_tokens: int
    outstanding_tokens: int
    spent_cost_usd: Decimal
    outstanding_cost_usd: Decimal
    unknown_calls: int
    admission_halted: bool = False
    halt_reason: str | None = None
    halt_evidence_refs: tuple[ArtifactRef, ...] = ()

    @property
    def charged_tokens(self):
        return self.spent_tokens + self.outstanding_tokens

    @property
    def charged_cost_usd(self):
        return self.spent_cost_usd + self.outstanding_cost_usd


class ReconciliationReport(Contract):
    unknown_dispatch_ids: tuple[str, ...]
    blocked_slots: tuple[str, ...]
    unsent_slots: tuple[str, ...]
    closed: bool
    dispositions: tuple[DispositionRecord | CandidateDispositionRecord, ...]
    admission_halted: bool = False
    halt_reason: str | None = None
    halt_evidence_refs: tuple[ArtifactRef, ...] = ()


@dataclass(frozen=True, slots=True)
class HistoricalEvidence:

    _ledger: 'Ledger'

    def __post_init__(self):
        if type(self._ledger) is not Ledger:
            raise TypeError('historical evidence requires an exact Ledger owner')

    def is_bound_to(self, ledger):return self._ledger is ledger
    @property
    def plan(self):return self._ledger.plan
    @property
    def registry(self):return self._ledger.registry
    def records(self, record_type=None):return self._ledger.records(record_type)
    def dispatches(self):return self._ledger.dispatches()
    def dispatch_transport_error(self, dispatch_id):return self._ledger.dispatch_transport_error(dispatch_id)
    def attempt_checkpoints(self, attempt_id):return self._ledger.attempt_checkpoints(attempt_id)
    def read_artifact(self, ref):return self._ledger.read_artifact(ref)
    def artifact_path(self, ref):return self._ledger.artifact_path(ref)
    def _read_hash(self, digest):return self._ledger._read_hash(digest)


class Ledger:

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._closed:
            return
        self._closed = True
        if self._conn is not None:
            self._conn.close()
        fcntl.flock(self._lock_file, fcntl.LOCK_UN)
        self._lock_file.close()

    @contextmanager
    def _transaction(self):
        with self._mutex:
            if self._closed:
                raise LedgerError('controller closed')
            self._conn.execute('BEGIN IMMEDIATE')
            try:
                yield
                self._conn.execute('COMMIT')
            except BaseException:
                self._conn.execute('ROLLBACK')
                raise

    @staticmethod
    def _fsync_dir(path):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _run_closed(self):
        return self._conn.execute("SELECT 1 FROM metadata WHERE key='closed'").fetchone() is not None

    def _receipt(self, dispatch_id):
        row = self._conn.execute('SELECT * FROM dispatches WHERE dispatch_id=?', (dispatch_id,)).fetchone()
        if row is None:
            raise LedgerError('unknown dispatch identity')
        return row, parse_dispatch_receipt(row['receipt'])

    def _update(self, receipt, *, event=None):
        self._conn.execute('UPDATE dispatches SET receipt=? WHERE dispatch_id=?',
            (canonical_bytes(receipt), receipt.dispatch_id))
        self._conn.execute('INSERT INTO events(dispatch_id,payload) VALUES (?,?)',
            (receipt.dispatch_id, canonical_bytes(event or receipt)))

    def dispatches(self) -> tuple[DispatchReceipt, ...]:
        with self._mutex:
            return tuple(parse_dispatch_receipt(row['receipt']) for row in
                self._conn.execute('SELECT receipt FROM dispatches ORDER BY rowid'))

    def budget(self) -> BudgetSnapshot:
        with self._mutex:
            requests = physical = captured = spent_tokens = outstanding_tokens = unknown = 0
            spent_cost = outstanding_cost = Decimal(0)
            for row in self._conn.execute('SELECT * FROM dispatches'):
                receipt = parse_dispatch_receipt(row['receipt'])
                requests += 1
                physical += row['started']
                captured += int(receipt.delivery == 'response_captured')
                if receipt.delivery == 'confirmed_not_sent':
                    continue
                if row['spent_tokens'] is not None and row['spent_cost'] is not None:
                    spent_tokens += row['spent_tokens']
                    spent_cost += Decimal(row['spent_cost'])
                else:
                    outstanding_tokens += receipt.reserved_tokens
                    outstanding_cost += receipt.reserved_cost_usd
                    unknown += int(receipt.delivery in {'dispatch_started', 'delivery_unknown', 'response_captured'})
            return BudgetSnapshot(charged_requests=requests, dispatch_starts=physical, captured_responses=captured,
                spent_tokens=spent_tokens, outstanding_tokens=outstanding_tokens,
                spent_cost_usd=spent_cost, outstanding_cost_usd=outstanding_cost, unknown_calls=unknown, **self._halt_state())

    def _halt_state(self):
        import json
        row = self._conn.execute("SELECT value FROM metadata WHERE key='admission_halted'").fetchone()
        if row is None:
            return dict(admission_halted=False, halt_reason=None, halt_evidence_refs=())
        state = json.loads(row['value'])
        refs = tuple(ArtifactRef.model_validate(ref) for ref in state['halt_evidence_refs'])
        self._verify_refs(refs)
        return dict(admission_halted=True, halt_reason=state['halt_reason'], halt_evidence_refs=refs)

    def _admit(self):
        if self._halt_state()['admission_halted']:
            raise LedgerError('admission halted pending trusted reconciliation in a new run')


    def _verify_profile_policies(self, profile):
        try:
            now = self.clock.now() if self.clock is not None else datetime.now(timezone.utc)
        except Exception as exc:
            raise EvidenceVerificationError('clock_invalid') from exc
        if not isinstance(now, datetime) or now.tzinfo is None or now.utcoffset() != timezone.utc.utcoffset(now):
            raise EvidenceVerificationError('clock_invalid')
        for evidence, policies in ((profile.capability, self.capability_policies), (profile.tariff, self.tariff_policies)):
            if now < evidence.observed_at or now < evidence.effective_from:
                raise EvidenceVerificationError('evidence_not_effective')
            if now >= evidence.expires_at:
                raise EvidenceVerificationError('evidence_expired')
            policy = policies.get(evidence.verifier_id)
            if policy is None:
                raise EvidenceVerificationError('missing_policy')
            if getattr(policy, 'verifier_id', None) != evidence.verifier_id:
                raise EvidenceVerificationError('verifier_mismatch')
            try:
                result = policy.verify(profile, evidence, self, now=now)
            except EvidenceVerificationError:
                raise
            except Exception as exc:
                raise EvidenceVerificationError('source_unverified') from exc
            if result is not None:
                raise EvidenceVerificationError('source_unverified')

    def _registry_reservation(self, logical_key, recipe_hash, max_tokens, max_cost, *, slot_id,
            attempt_id, request_hash, output_schema_hash, reserved_input_tokens, reserved_output_tokens,
            input_bound, model, retry_of, role, profile_id, prepared_request):
        if role is None or profile_id is None or prepared_request is None or slot_id not in self.plan.planned_slot_ids:
            raise LedgerError('registry reservation requires role/profile/prepared request and planned slot')
        q = PreparedRequest.model_validate_json(canonical_bytes(prepared_request))
        if isinstance(self.plan, JobRunPlan):
            from .job_protocol import resolve_job_profile
            from .job_models import JobPacket
            packet = JobPacket.model_validate_json(self._read_hash(q.request_hash))
            profile = resolve_job_profile(self, role, packet.arm_id)
        else:
            profile = self.registry.for_role(role)
        if profile_id != profile.profile_id or q.role != role or (model is not None and model != profile.requested_model):
            raise LedgerError('role/profile/model differs from frozen assignment')
        bound = RegistryInputTokenBound.model_validate_json(canonical_bytes(input_bound))
        bound.validate_for(q, profile)
        if (request_hash != q.request_hash or output_schema_hash != q.output_schema_hash
                or reserved_input_tokens != bound.input_tokens or reserved_output_tokens != bound.output_tokens):
            raise LedgerError('explicit arguments differ from prepared request/bound')
        self._verify_refs(bound)
        prepared_ref = self.put_artifact(canonical_bytes(q))
        if self.token_bound_policy is None or self.token_bound_policy(bound, self) is not True:
            raise PolicyRequired('trusted token-bound policy required')
        bound_ref = self.put_artifact(canonical_bytes(bound))
        receipt = RegistryDispatchReceipt(dispatch_id=uuid4().hex, logical_key=logical_key, attempt_id=attempt_id,
            model=profile.requested_model, delivery='reserved', reserved_tokens=max_tokens, reserved_cost_usd=max_cost,
            reserved_input_tokens=reserved_input_tokens, reserved_output_tokens=reserved_output_tokens,
            evidence_refs=(prepared_ref, bound_ref), retry_of=retry_of, prepared_request_hash=q.digest(),
            **{key:getattr(q,key) for key in RequestProvenance.model_fields})
        receipt.validate_for(q,profile,bound)
        return receipt

    def _validate_registry_receipt(self, receipt, *, fresh):
        if not isinstance(receipt, RegistryDispatchReceipt):
            raise LedgerError('registry requires v2 receipt')
        q = PreparedRequest.model_validate_json(self._read_hash(receipt.prepared_request_hash))
        if isinstance(self.plan, JobRunPlan):
            from .job_protocol import resolve_job_profile
            from .job_models import JobPacket
            packet = JobPacket.model_validate_json(self._read_hash(q.request_hash))
            profile = resolve_job_profile(self, receipt.role, packet.arm_id)
        else:
            profile = self.registry.for_role(receipt.role)
        q.validate_for(profile, self.read_artifact(q.wire_body), registry_hash=self.registry.digest(), recipe_hash=self.plan.recipe.digest())
        self._read_hash(q.request_hash)
        self._read_hash(q.output_schema_hash)
        if len(receipt.evidence_refs) < 2:
            raise LedgerError('stored prepared/bound evidence missing')
        if receipt.evidence_refs[0].sha256 != receipt.prepared_request_hash:
            raise LedgerError('prepared evidence substituted')
        bound = RegistryInputTokenBound.model_validate_json(self.read_artifact(receipt.evidence_refs[1]))
        self._verify_refs(bound)
        receipt.validate_for(q, profile, bound)
        if fresh:
            self._verify_profile_policies(profile)
            if self.token_bound_policy is None or self.token_bound_policy(bound, self) is not True:
                raise PolicyRequired('trusted token-bound policy required at durable start')
        return q, profile, bound


    def start_dispatch(self, dispatch_id: str) -> DispatchReceipt:
        with self._transaction():
            self._admit()
            row, receipt = self._receipt(dispatch_id)
            if self.registry is not None:
                self._validate_registry_receipt(receipt, fresh=True)
            latest = self.latest_dispositions().get(row['slot_id'])
            confirmed_retry = (latest and latest.disposition == 'blocked_infra' and receipt.retry_of
                and latest.attempt_id == receipt.attempt_id
                and self._receipt(receipt.retry_of)[1].delivery == 'confirmed_not_sent')
            if self._run_closed() or receipt.delivery != 'reserved' or (latest and not confirmed_retry):
                raise LedgerError('dispatch cannot replay or start on closed work')
            receipt = receipt.model_copy(update={'delivery': 'dispatch_started'})
            self._conn.execute('UPDATE dispatches SET started=1 WHERE dispatch_id=?', (dispatch_id,))
            self._update(receipt)
        return receipt

    def finish_dispatch(self, dispatch_id: str, delivery: Delivery,
                        evidence_refs: tuple[ArtifactRef, ...], error: AgentError | None) -> DispatchReceipt:
        if delivery not in {'response_captured', 'delivery_unknown'}:
            raise LedgerError('transport cannot certify non-delivery or restart a call')
        with self._transaction():
            _, receipt = self._receipt(dispatch_id)
            if receipt.delivery != 'dispatch_started':
                raise LedgerError('only a started dispatch may finish')


            receipt = parse_dispatch_receipt(canonical_bytes(receipt.model_copy(update={
                'delivery': delivery, 'evidence_refs': receipt.evidence_refs + evidence_refs})))
            self._update(receipt, event={'receipt': receipt.model_dump(mode='json'),
                'error': error.model_dump(mode='json') if error else None})
        return receipt

    def dispatch_transport_error(self, dispatch_id: str) -> AgentError | None:

        from .gates import strict_json
        with self._mutex:
            _, receipt = self._receipt(dispatch_id)
            if receipt.delivery not in {'response_captured', 'delivery_unknown'}:
                raise LedgerError('dispatch has no terminal transport outcome')
            outcomes = []
            try:
                for row in self._conn.execute(
                        'SELECT payload FROM events WHERE dispatch_id=? ORDER BY rowid', (dispatch_id,)):
                    event = strict_json(row['payload'])
                    if not isinstance(event, dict):
                        raise ValueError('invalid event shape')
                    if 'receipt' not in event:
                        continue
                    if set(event) != {'receipt', 'error'}:
                        raise ValueError('invalid finish event shape')
                    finished = parse_dispatch_receipt(canonical_bytes(event['receipt']))
                    error = AgentError.model_validate(event['error']) if event['error'] is not None else None
                    outcomes.append((finished, error))
            except (ValueError, TypeError, KeyError) as exc:
                raise LedgerError('invalid durable transport finish evidence') from exc
            if len(outcomes) != 1 or outcomes[0][0] != receipt:
                raise LedgerError('missing, ambiguous or mismatched durable transport finish evidence')
            return outcomes[0][1]

    def _has_overage_evidence(self, dispatch_id: str) -> bool:
        from .gates import strict_json


        for row in self._conn.execute('SELECT payload FROM events WHERE dispatch_id=?', (dispatch_id,)):
            event = strict_json(row['payload'])
            halt = event.get('admission_halted') if isinstance(event, dict) else None
            if (isinstance(halt, dict) and halt.get('dispatch_id') == dispatch_id
                    and halt.get('halt_reason') == 'provider_usage_exceeds_reservation'):
                return True
        return False

    def confirm_not_sent(self, dispatch_id: str, proof: ArtifactRef) -> DispatchReceipt:
        self.read_artifact(proof)
        with self._transaction():
            row, receipt = self._receipt(dispatch_id)
            if (receipt.delivery not in {'dispatch_started', 'delivery_unknown'} or row['spent_tokens'] is not None
                    or self._has_overage_evidence(dispatch_id)):
                raise LedgerError('non-delivery proof conflicts with state')
            if self.non_delivery_policy is None or self.non_delivery_policy(receipt, proof) is not True:
                raise PolicyRequired('trusted authoritative non-delivery policy required')
            receipt = receipt.model_copy(update={'delivery': 'confirmed_not_sent',
                'evidence_refs': receipt.evidence_refs + (proof,)})
            self._update(receipt)
        return receipt


    def _verify_refs(self, value):
        if isinstance(value, ArtifactRef):
            self.read_artifact(value)
        elif isinstance(value, Contract):
            for field in type(value).model_fields:
                self._verify_refs(getattr(value, field))
        elif isinstance(value, dict):
            for item in value.values():
                self._verify_refs(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                self._verify_refs(item)

    _identity = staticmethod(record_identity)

    def _append(self, record):
        payload = canonical_bytes(record)
        identity = self._identity(record)
        prior = self._conn.execute('SELECT payload FROM records WHERE identity=?', (identity,)).fetchone()
        if prior:
            if prior['payload'] != payload:
                raise LedgerError('immutable record identity already has different evidence')
            return
        self._conn.execute('INSERT INTO records(identity,record_type,digest,payload) VALUES (?,?,?,?)',
            (identity, record.record_type, canonical_hash(payload), payload))

    def _persist_halt(self, receipt, raw_ref, usage):
        halt = dict(halt_reason='provider_usage_exceeds_reservation',
            halt_evidence_refs=[raw_ref.model_dump(mode='json')], dispatch_id=receipt.dispatch_id,
            usage=usage.model_dump(mode='json'))
        self._conn.execute("INSERT OR IGNORE INTO metadata VALUES ('admission_halted',?)", (canonical_bytes(halt),))
        self._conn.execute('INSERT INTO events(dispatch_id,payload) VALUES (?,?)',
            (receipt.dispatch_id, canonical_bytes({'admission_halted': halt})))

    @staticmethod
    def _overage(receipt, usage, tariff, cost=None):
        if cost is None:
            cost = usage.input_tokens * tariff.input_per_token + usage.output_tokens * tariff.output_per_token
        return (usage.input_tokens > receipt.reserved_input_tokens or usage.output_tokens > receipt.reserved_output_tokens
            or usage.total_tokens > receipt.reserved_tokens or cost > receipt.reserved_cost_usd)

    def _capture_native_overage(self, record, raw_ref, raw):


        if self.registry is None:
            return
        from .accounting import native_accounting, native_cost
        halted = False
        dispatch = getattr(record, 'dispatch', None)
        dispatch_id = getattr(dispatch, 'dispatch_id', None)
        if dispatch_id is None:
            return
        with self._transaction():
            _, receipt = self._receipt(dispatch_id)
            if (not isinstance(receipt,RegistryDispatchReceipt)
                    or receipt.delivery not in {'response_captured','delivery_unknown'}
                    or raw_ref not in receipt.evidence_refs):
                return
            if isinstance(self.plan, JobRunPlan):
                from .job_protocol import resolve_job_profile
                from .job_models import JobPacket
                packet = JobPacket.model_validate_json(self._read_hash(receipt.request_hash))
                profile = resolve_job_profile(self, receipt.role, packet.arm_id)
            else:
                profile = self.registry.for_role(receipt.role)
            try:
                _, usage = native_accounting(raw,profile)
                cost = native_cost(raw,profile,usage) if usage is not None else None
            except ValueError:
                return
            if usage is not None and self._overage(receipt,usage,profile.tariff,cost):
                self._persist_halt(receipt,raw_ref,usage)
                halted = True
        if halted:
            raise LedgerError('provider usage exceeds reservation; admission halted and full debit retained')


    def records(self, record_type: str | None = None) -> tuple[PersistenceRecord, ...]:
        with self._mutex:
            query = 'SELECT digest,payload FROM records'
            params = ()
            if record_type:
                query += ' WHERE record_type=?'
                params = (record_type,)
            rows = self._conn.execute(query + ' ORDER BY seq', params).fetchall()
            records = []
            for row in rows:
                if canonical_hash(row['payload']) != row['digest']:
                    raise LedgerError('persisted record checksum mismatch')
                records.append(parse_record(row['payload']))
            return tuple(records)

    def _record_recipe(self, record):
        if isinstance(record, CaseRecord):
            return record.case.recipe_hash
        if isinstance(record, AttemptRecord):
            return record.attempt.recipe_hash
        return record.recipe_hash

    def record_evidence(self, record: CaseRecord | AttemptRecord | AuditRecord) -> None:
        record = parse_record(canonical_bytes(record))
        if not isinstance(record, (CaseRecord, AttemptRecord, AuditRecord)):
            raise LedgerError('record_evidence accepts case, attempt or audit only')
        if self._record_recipe(record) != self.plan.recipe.digest():
            raise RecipeMismatch('evidence recipe differs from frozen run')
        self._verify_refs(record)
        with self._transaction():
            if isinstance(record, (CaseRecord, AttemptRecord)):
                slot_id = record.case.slot_id if isinstance(record, CaseRecord) else record.attempt.slot_id
                if slot_id not in self.plan.planned_slot_ids:
                    raise LedgerError('unplanned evidence slot')
            if isinstance(record, AuditRecord) and record.supersedes:
                prior = self._conn.execute('SELECT payload FROM records WHERE identity=?', ('audit:' + record.supersedes,)).fetchone()
                if prior is None:
                    raise LedgerError('superseded audit missing')
                audit = parse_record(prior['payload'])
                if (audit.case_hash, audit.attempt_id) != (record.case_hash, record.attempt_id):
                    raise LedgerError('audit supersession cannot change case/attempt')
            self._append(record)

    def has_slot_dispatches(self, slot_id: str) -> bool:

        if slot_id not in self.plan.planned_slot_ids:
            raise LedgerError('unplanned dispatch query slot')
        with self._mutex:
            return self._conn.execute(
                'SELECT 1 FROM dispatches WHERE slot_id=? LIMIT 1', (slot_id,)).fetchone() is not None

    def has_attempt_checkpoints(self, slot_id: str) -> bool:

        if slot_id not in self.plan.planned_slot_ids:
            raise LedgerError('unplanned journal query slot')
        with self._mutex:
            return self._conn.execute(
                'SELECT 1 FROM attempt_checkpoints WHERE slot_id=? LIMIT 1', (slot_id,)).fetchone() is not None


    def latest_dispositions(self) -> dict[str, DispositionRecord]:
        return {record.slot_id: record for record in self.records()
                if isinstance(record, (DispositionRecord, CandidateDispositionRecord))}

    def materialize(self, record: DispositionRecord | ReleaseManifest):
        record = parse_record(canonical_bytes(record))
        if not isinstance(record, (DispositionRecord, CandidateDispositionRecord, JobCandidateRecord, ReleaseManifest)):
            raise LedgerError('only typed dispositions/releases may materialize')
        if record.run_id != self.plan.run_id or record.recipe_hash != self.plan.recipe.digest():
            raise RecipeMismatch('materialization run/recipe differs from frozen run')
        self._verify_refs(record)
        with self._transaction():
            if isinstance(record, JobCandidateRecord):
                if not isinstance(self.plan, JobRunPlan) or record.job_id not in self.plan.planned_slot_ids:
                    raise LedgerError('candidate requires its planned job')
                if record.job_type != self.plan.job_type:
                    raise LedgerError('candidate job type differs from plan')
            if isinstance(record, (DispositionRecord, CandidateDispositionRecord)):
                if isinstance(self.plan, JobRunPlan) != isinstance(record, CandidateDispositionRecord):
                    raise LedgerError('job and episode dispositions cannot cross plan kinds')
                if record.slot_id not in self.plan.planned_slot_ids:
                    raise LedgerError('unplanned disposition slot')
                previous = self.latest_dispositions().get(record.slot_id)
                if previous and previous != record and record.supersedes != canonical_hash(previous):
                    raise LedgerError('disposition changes require explicit hash supersession')
                if not previous and record.supersedes is not None:
                    raise LedgerError('disposition supersedes missing evidence')
            if isinstance(record, ReleaseManifest) and isinstance(self.plan, JobRunPlan):
                raise PolicyRequired('candidate jobs cannot materialize an episode release')
            if isinstance(record, (ReleaseManifest, CandidateDispositionRecord, JobCandidateRecord)) or record.disposition == 'accepted':
                if self.materialize_policy is None or self.materialize_policy(record, self) is not True:
                    raise PolicyRequired('trusted L3 acceptance/release policy required')
            self._append(record)
        self.rebuild_index()
        return record


class ControllerPreparation:

    _preparation_storage = True
    _transaction = Ledger._transaction
    _fsync_dir = staticmethod(Ledger._fsync_dir)
    artifact_path = Ledger.artifact_path
    read_artifact = Ledger.read_artifact
    __enter__ = Ledger.__enter__
    __exit__ = Ledger.__exit__

    def close(self):


        with self._mutex:
            Ledger.close(self)

    @classmethod
    def create(cls, root: Path, identity: PreparationIdentity) -> ControllerPreparation:
        return cls(root, identity, create=True)

    @classmethod
    def open(cls, root: Path, identity: PreparationIdentity) -> ControllerPreparation:
        return cls(root, identity, create=False)


    def _check_owner(self, owner):
        from .official_train import OfficialTrainStateOwner
        if type(owner) is not OfficialTrainStateOwner:
            raise LedgerError('exact official TRAIN state owner required')
        if (owner._runtime_identity != self.identity.runtime_hash
                or owner._root_identity != self.identity.data_root_hash
                or owner._exclusions_hash != self.identity.exclusions_hash
                or not set(self.identity.source_ids) <= owner._allowed):
            raise RecipeMismatch('official TRAIN owner configuration differs from preparation')


    def restore(self, owner: OfficialTrainStateOwner) -> tuple[OfficialTrainStateBinding, ...]:
        from .train_asr import OfficialTrainStateBinding
        with self._mutex:
            if self._closed:raise LedgerError('controller closed')
            self._check_owner(owner)
            _validate_preparation(self,identity=self.identity)
            rows = self._conn.execute('SELECT * FROM preparation_captures').fetchall()
            if any(row['state'] != 'complete' for row in rows):raise LedgerError('incomplete capture remains blocked')
            captures = {row['source_id']:_preparation_capture(self,self.identity,row['source_id'],
                ArtifactRef.model_validate_json(row['envelope'])) for row in rows}
            ordered = tuple(captures[source] for source in self.identity.source_ids if source in captures)
            reconstructed = owner.with_expected_captures(tuple(item[2] for item in ordered))
            result = tuple(OfficialTrainStateBinding(reconstructed,snapshot,envelope.snapshot_ref)
                for envelope,snapshot,_ in ordered)
            for binding in result:binding.verify(binding.snapshot.source_id,binding.snapshot_ref,self)
            return result


    def load_bundle(self) -> PreparedBundle:
        with self._mutex:
            if self._closed:raise LedgerError('controller closed')
            _, _, bundle, _ = _validate_preparation(self,identity=self.identity)
            if bundle is None:raise LedgerError('preparation has not been sealed')
            return bundle

    def bind_final_plan(self, plan: RegistryRunPlan) -> PreparationAuthority:
        plan = RegistryRunPlan.model_validate_json(canonical_bytes(plan))
        with self._transaction():
            _, state, bundle, authority = _validate_preparation(self,identity=self.identity)
            if state != b'sealed' or bundle is None:raise LedgerError('sealed preparation required')
            if plan.recipe.parameters.get('preparation_seal') != bundle.digest():
                raise RecipeMismatch('final plan must contain the exact preparation seal')
            if authority is not None:
                if self.read_artifact(authority.expected_final_plan_ref) != canonical_bytes(plan):
                    raise RecipeMismatch('expected final plan is immutable')
                return authority
            ref = Ledger.put_artifact(self,canonical_bytes(plan))
            authority = PreparationAuthority(schema_version='1',
                bundle_ref=ArtifactRef.model_validate_json(_preparation_meta(self,'bundle')),expected_final_plan_ref=ref)
            self._conn.execute('INSERT INTO metadata VALUES (?,?)',('preparation.authority',canonical_bytes(authority)))
            return authority
