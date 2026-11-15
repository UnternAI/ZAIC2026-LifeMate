from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

Verdict = Literal['ok', 'reject', 'unsure']
Mode = Literal['both', 'speech_only', 'other_app']
Stage = Literal['package', 'habit_gate', 'audit', 'select', 'think', 'union', 'handover']


class AuditVoteGen(BaseModel):
    verdict: Verdict
    category: str
    reason: str
    checks: list[str] | None = None


class AdjudicationGen(BaseModel):
    upheld: StrictBool
    evidence: str = ''

    @classmethod
    def answer_line(cls) -> str:
        upheld, evidence = cls.model_fields
        return ('Return ONLY JSON: {' + f'"{upheld}": true | false, "{evidence}": '
                + '"<one or two sentences with the concrete facts from the case that decide it>"}.')


class Working(BaseModel):
    model_config = ConfigDict(extra='forbid', populate_by_name=True)


class SetSpec(Working):
    name: str = Field(pattern=r'^[A-Za-z0-9_-]+$')
    export: Path
    kind: Literal['mixed', 'new_app', 'counter_example', 'one_sided']
    audit_mode: Mode = 'both'
    extra_file: Path | None = None
    ids_file: Path | None = None
    inherit_from: Path | None = None
    also_ok: list[Path] = Field(default_factory=list)
    gates: bool = True
    group: str | None = Field(default=None, pattern=r'^[A-Za-z0-9_-]+$')

    package_input: bool = False


class SessionRef(Working):
    id: str
    set: str
    export: Path
    family: str | None = None
    slot: str | None = None
    seed: int | None = None
    label_source: str = 'reference'
    behaviour: str


class GateResult(Working):
    name: str
    status: Literal['pass', 'fail', 'unknown']
    reasons: list[str]
    input_sha: str
    checker_version: str
    evidence: list[str]


def gates_pass(required: set[str], results: list[GateResult]) -> bool:
    by_name = {g.name: g for g in results}
    return bool(required) and all(n in by_name and by_name[n].status == 'pass'
                                  and by_name[n].input_sha and by_name[n].checker_version
                                  and by_name[n].evidence for n in required)


class Persisted(BaseModel):
    model_config = ConfigDict(extra='forbid', populate_by_name=True)
    schema_version: Literal['1.0'] = '1.0'

    def legacy_dict(self) -> dict:
        return self.model_dump(mode='json', exclude={'schema_version'})

    def save(self, path: Path) -> None:
        path.write_text(self.model_dump_json(indent=2) + '\n', encoding='utf-8')
        type(self).read(path)

    @classmethod
    def read(cls, path: Path):
        return cls.model_validate_json(path.read_bytes())


class AuditVerdict(Persisted):
    id: str
    verdict: Verdict
    category: str = 'none'
    reason: str = ''
    votes: list[dict[str, Any]] | None = None
    adjudicated: dict[str, Any] | None = None
    set: str | None = None
    file: str | None = None


class PackageReport(Persisted):
    items: int
    sets: dict[str, int]
    kinds: dict[str, int]
    missing_world: int
    apps: int
    app_conflicts: list[str]
    asr_entries: int
    asr_conflicts: int
    asr_filled_from_case_blobs: int
    audio_without_speech: int
    label_tools_not_in_catalog: list[str]
    installed_tools_not_in_catalog: int
    behaviour: dict[str, int]
    with_history: int
    label_calls: int
    label_calls_on_train_apps: int


class ThinkRunStatus(Persisted):
    package: Path
    work: Path
    hint: str
    width: int = Field(ge=1, le=24)
    status: Literal['complete', 'blocked_infra', 'unsent', 'delivery_unknown']
    returncode: int | None = None
    rows: int = 0
    rows_with_thinking: int = 0
    evidence: list[str] = Field(default_factory=list)


class BatchMix(Persisted):
    mixed: float = 0.55
    counter_example: float = 0.20
    new_app: float = 0.15
    no_call: float = 0.05
    ask_max: float = 0.08


class BatchReport(Persisted):
    counts: dict[str, dict[str, int]] = Field(default_factory=dict)
    targets: BatchMix = Field(default_factory=BatchMix)
    measured_mix: dict[str, float] = Field(default_factory=dict)
    mix_delta: dict[str, float] = Field(default_factory=dict)
    gate_counts: dict[str, int] = Field(default_factory=dict)
    audit_categories: dict[str, int] = Field(default_factory=dict)
    thinking_rows: int = 0
    rows_with_thinking: int = 0
    leak_gate: GateResult | None = None
    incomplete: list[str] = Field(default_factory=list)
    requests: dict[str, int] = Field(default_factory=dict)


import re
