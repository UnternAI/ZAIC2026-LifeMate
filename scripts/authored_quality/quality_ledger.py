from __future__ import annotations

import copy
import csv
import fcntl
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal, Annotated, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator


REGISTRY = json.loads(Path(__file__).with_name('reason_codes.json').read_text())
ROUTES = REGISTRY.pop('_routes')
FINAL = Literal['accepted', 'repaired_accepted', 'rejected', 'blocked_infra', 'unsent', 'repair_queued']


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode()


def content_id(value):
    return hashlib.sha256(canonical({k: v for k, v in value.items() if k not in {'id', 'at'}})).hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


class Record(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    id: str = ''


class Feedback(Record):
    type: Literal['feedback'] = 'feedback'
    unit_id: str
    verdict_ref: str
    observed: str
    expected: str
    origin_stage: str
    owner: str
    allowed_change_scope: list[str]
    frozen_invariants: list[str]
    required_retests: list[str]
    visible_to: list[str]

    affected_verdict_refs: list[str] = Field(default_factory=list)
    round_units: int | None = None
    batch: str = 'default'
    round_id: str = '0'

    @model_validator(mode='after')
    def isolation(self):
        if set(x.lower().replace('-', '_') for x in self.visible_to) & {'blind_solver','blind_planner','solver','planner','judge','teacher'}:
            raise ValueError('feedback visibility leak')
        return self


class RepairAttempt(Record):
    type: Literal['repair'] = 'repair'
    unit_id: str
    feedback_ref: str
    round: int
    route: ROUTE
    input_version: str
    output_version: str | None = None
    what_changed: str
    prefix_changed: dict[int, bool]
    result_verdict_refs: list[str] = Field(default_factory=list)
    phase: Literal['preseal','postseal'] = 'preseal'
    kept_thinking_steps: list[int] = Field(default_factory=list)
    redrawn_steps: list[int] = Field(default_factory=list)
    canonical_order_receipts: dict[int, str] = Field(default_factory=dict)
    decision_ref: str | None = None
    datetime_call: bool = False
    triage_qualified: bool = False
    strict_v1: bool = False
    supersedes: str | None = None


class Regrade(Record):
    type: Literal['regrade'] = 'regrade'
    unit_id: str
    old_verdict_ref: str
    new_verdict_ref: str
    decision_ref: str


class Disposition(Record):
    type: Literal['disposition'] = 'disposition'
    unit_id: str
    final: FINAL
    rounds: int
    reason: str
    final_version: str | None = None
    supersedes: str | None = None
    at: str = Field(default_factory=now)


RecordType = Annotated[Union[QualityVerdict, Feedback, RepairAttempt, Regrade, Disposition], Field(discriminator='type')]
ADAPTER = TypeAdapter(RecordType)


def active_repairs(records):
    repairs=[r for r in records if isinstance(r,RepairAttempt)]
    superseded={r.supersedes for r in repairs if r.supersedes}
    return [r for r in repairs if r.id not in superseded]


def read_records(path):
    p = Path(path)
    if not p.exists():
        return []
    records = []
    with p.open() as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            obj = ADAPTER.validate_python(raw)


            if obj.id != content_id(raw):
                raise ValueError(f'content id mismatch at line {n}')
            records.append(obj)
    return records


class QualityLedger:


    def _read(self, path):
        path = Path(path)
        stat = path.stat() if path.exists() else None
        stamp = (stat.st_size, stat.st_mtime_ns) if stat else None
        cached = self._cache.get(path)
        if cached is None or cached[0] != stamp:
            self._cache[path] = (stamp, read_records(path))
        return list(self._cache[path][1])

    def records(self):
        return self._read(self.path)

    def feedbacks(self):
        return self._read(self.feedback_path)

    def _append(self, record, path=None):
        path = Path(path or self.path)
        raw = record.model_dump(mode='json')
        raw['id'] = content_id(raw)
        record = ADAPTER.validate_python(raw)
        path.parent.mkdir(parents=True, exist_ok=True)
        prior_records = self._read(path)
        if any(r.id == record.id for r in prior_records):
            return record.id
        with path.open('a') as f:
            f.write(record.model_dump_json() + '\n')
            f.flush()
            import os
            os.fsync(f.fileno())
        stat = path.stat()
        self._cache[path] = ((stat.st_size, stat.st_mtime_ns), prior_records + [record])
        return record.id

    def _get(self, ref, cls, records=None):
        match = next((r for r in (records if records is not None else self.records()+self.feedbacks()) if r.id == ref), None)
        if not isinstance(match, cls):
            raise ValueError('missing or wrong record reference')
        return match

    def record_verdict(self, **kwargs):
        if kwargs.get('source') == 'backfill':
            gate = kwargs['gate']
            raw = kwargs.get('reason_codes', [])
            if kwargs['verdict'] == 'fail' and (not raw or raw == ['lb_score_low']):
                kwargs['reason_codes'] = ['unmapped:first_failure']
            else:
                mapped = []
                for c in raw:
                    if c in REGISTRY.get(gate, {}) or c in QUALIFIERS | UNKNOWN or c.startswith('unmapped'):
                        mapped.append(c)
                    else:
                        mapped.append('unmapped')

                        kwargs['evidence_refs'] = [*kwargs.get('evidence_refs', []), 'raw_code:' + c]
                kwargs['reason_codes'] = list(dict.fromkeys(mapped))
        record = QualityVerdict(**kwargs)
        with self.transaction():
            return self._append(record)


    @staticmethod
    def key(v):
        return v.lineage_key, v.seed, v.step, v.gate

    def closing_gates(self, route, v):
        return [v.gate] if route in {'CHECKER','RESEND'} else ROUTES[route]['closing_gates']

    def record_repair(self, feedback_ref, route, input_version, output_version, what_changed,
                      prefix_changed, result_verdict_refs=(), **kwargs):
        with self.transaction():
            records = self.records()
            f = self._get(feedback_ref, Feedback)
            v = self._get(f.verdict_ref, QualityVerdict, records)
            if input_version != v.version:
                raise ValueError('repair input must match failed version')
            if not what_changed.strip():
                raise ValueError('named change required')
            allowed = set()
            for code in v.reason_codes:
                allowed.update(REGISTRY.get(v.gate, {}).get(code, {}).get('routes', []))
            if route == 'CHECKER' and v.gate not in {'I0','P0'}:
                allowed.add('CHECKER')
            if route not in allowed:
                raise ValueError('route not allowed for reason')
            if route == 'TEACHER_PROMPT' and f.origin_stage != 'generator':
                raise ValueError('teacher hint change requires generator escalation')
            old = active_repairs(records)
            same = [x for x in old if self.key(self._get(self._get(x.feedback_ref, Feedback).verdict_ref, QualityVerdict, records)) == self.key(v)]

            identity = (feedback_ref, route, input_version, output_version, what_changed, prefix_changed, list(result_verdict_refs))
            completion=None
            for x in same:
                if identity[:6] == (x.feedback_ref,x.route,x.input_version,x.output_version,x.what_changed,x.prefix_changed):
                    if x.result_verdict_refs and list(result_verdict_refs)!=x.result_verdict_refs:
                        raise ValueError('completed repair results are immutable; remeasurement is a verdict')
                    if not x.result_verdict_refs and result_verdict_refs:completion=x
                if identity == (x.feedback_ref,x.route,x.input_version,x.output_version,x.what_changed,x.prefix_changed,x.result_verdict_refs):
                    return x.id
            counted = [x for x in same if x.route not in {'CHECKER','RESEND','REJECT'}]
            round_no = completion.round if completion else len(counted)+1
            limit = 6 if route == 'DRAW' and v.gate == 'T1' else 1 if route in {'MASK','TEACHER_PROMPT'} else 2
            code_limits=[REGISTRY[v.gate][c]['max_rounds'] for c in v.reason_codes if c in REGISTRY[v.gate]]
            if code_limits and route not in {'MASK','TEACHER_PROMPT','CHECKER','RESEND','REJECT'}:limit=min(limit,*code_limits)
            used = sum(x.route == route for x in same) if v.gate == 'T1' else len(counted)
            if not completion and route not in {'CHECKER','RESEND','REJECT'} and used >= limit:
                raise ValueError('repair round cap across versions')
            if not completion and route == 'RESEND' and sum(x.route == 'RESEND' for x in same) >= 2:
                raise ValueError('resend cap')
            makes = ROUTES.get(route, {}).get('makes_new_version', False)
            if makes and (not output_version or output_version == input_version):
                raise ValueError('new version required')
            if not makes and output_version is not None:
                raise ValueError('route makes no new unit version')
            phase = kwargs.get('phase','preseal')
            if makes:
                versions = {input_version,output_version}
                for x in old:
                    xv = self._get(self._get(x.feedback_ref,Feedback).verdict_ref,QualityVerdict,records)
                    if xv.lineage_key == v.lineage_key and x.phase == phase and ROUTES[x.route]['makes_new_version']:
                        versions.update([x.input_version,x.output_version])

                if len(versions) > (4 if phase == 'preseal' else 3):
                    raise ValueError('lineage version cap')
            closings = self.closing_gates(route, v)
            for ref in result_verdict_refs:
                result = self._get(ref,QualityVerdict,records)
                if result.gate == v.gate and result.gate_version != v.gate_version and route != 'CHECKER':
                    raise ValueError('changed gate threshold requires signed regrade')
                if result.gate not in closings or result.lineage_key != v.lineage_key or result.version != (output_version or input_version):
                    raise ValueError('result verdict outside closing gates or version/lineage')
            changed = [int(k) for k,b in prefix_changed.items() if b]
            kept = kwargs.get('kept_thinking_steps', [])
            for step in kept:
                if changed and step >= min(changed):
                    receipt = kwargs.get('canonical_order_receipts', {}).get(step)
                    if not (route == 'RENDER' and receipt and Path(receipt).is_file() and kwargs.get('decision_ref')):
                        raise ValueError('kept thinking on changed prefix or later step')
                    policy=self.root/'judges'/'d2_policy.json'
                    if policy.exists() and json.loads(policy.read_text()).get('status')=='reopened':
                        raise ValueError('D2 reopened: fresh draws required on changed prefixes')
                    proof=json.loads(Path(receipt).read_text())
                    if not proof.get('canonical_equal') or proof.get('old_canonical_sha') != proof.get('new_canonical_sha') or not proof.get('old_canonical_sha'):
                        raise ValueError('D2 canonical receipt invalid')
            if route == 'MASK' and (kwargs.get('datetime_call') or ('selection_mismatch' in v.reason_codes and not (kwargs.get('triage_qualified') and kwargs.get('strict_v1')))):
                raise ValueError('mask eligibility failed')
            return self._append(RepairAttempt(unit_id=v.unit_id,feedback_ref=feedback_ref,route=route,
                round=round_no,input_version=input_version,output_version=output_version,
                what_changed=what_changed,prefix_changed=prefix_changed,result_verdict_refs=list(result_verdict_refs),supersedes=completion.id if completion else None,**kwargs))

    def record_regrade(self, unit_id, old_verdict_ref, new_verdict_ref, decision_ref):
        if not decision_ref.strip():
            raise ValueError('signed decision required')
        with self.transaction():
            old=self._get(old_verdict_ref,QualityVerdict); new=self._get(new_verdict_ref,QualityVerdict)
            if old.unit_id != unit_id or new.unit_id != unit_id or old.gate != new.gate or old.version != new.version or old.gate_version == new.gate_version:
                raise ValueError('regrade requires same unit bytes and changed gate version')
            return self._append(Regrade(unit_id=unit_id,old_verdict_ref=old_verdict_ref,new_verdict_ref=new_verdict_ref,decision_ref=decision_ref))


def assert_feedback_roots_isolated(cwd, readable_roots, feedback_root=Q/'_feedback'):
    feedback_root=Path(feedback_root).resolve()
    if any(feedback_root.is_relative_to(Path(p).resolve()) for p in [cwd,*readable_roots]):
        raise ValueError('feedback is inside process readable roots')


def percent(a,b):
    return f'{100*a/b:.1f}%' if b else 'n/a'


def record_verdict(ledger, **kw):return ledger.record_verdict(**kw)
def open_feedback(ledger, *args, **kw):return ledger.open_feedback(*args, **kw)
def record_repair(ledger, *args, **kw):return ledger.record_repair(*args, **kw)
def record_regrade(ledger, *args, **kw):return ledger.record_regrade(*args, **kw)
def close_disposition(ledger, *args, **kw):return ledger.close_disposition(*args, **kw)
