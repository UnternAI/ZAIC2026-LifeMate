from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import hashlib

from ..model.verdict import ActionStage, ThinkingTask


class InsightRole(StrEnum):
    SOLVER = 'solver'
    VETTER = 'vetter'
    COMPLETION = 'completion'
    LOOKUP = 'lookup'


class EvidenceStrength(StrEnum):
    PAIRED = 'paired_measured'
    DIAGNOSTIC = 'diagnostic_measured'
    CONTRACT = 'contract_and_diagnostic'


@dataclass(frozen=True)
class SourceEvidence:
    owner: str
    commit: str
    path: str
    support: str
    counterevidence: str


@dataclass(frozen=True)
class Insight:
    principle_id: str
    sources: tuple[SourceEvidence, ...]
    strength: EvidenceStrength
    roles: tuple[InsightRole, ...]
    stages: tuple[ActionStage, ...]
    guidance: str


_ALL = tuple(InsightRole)
_ALL_STAGES = tuple(ActionStage)
_SV = (InsightRole.SOLVER, InsightRole.VETTER)


def _source(owner, commit, path, support, counterevidence):
    return SourceEvidence(owner, commit, path, support, counterevidence)


VERSION = 'expert-evidence-v2'


@dataclass(frozen=True)
class CompiledPrompt:
    text: str
    version: str
    sha256: str
    used_ids: tuple[str, ...]
    audit: tuple[Insight, ...]


def compile_prompt(role: InsightRole | str, *, task: ThinkingTask | str | None = None,
                   stage: ActionStage | str | None = None) -> CompiledPrompt:

    role = InsightRole(role)
    task = ThinkingTask(task) if task is not None else None
    stage = ActionStage(stage) if stage is not None else None
    selected = tuple(row for row in INSIGHTS if role in row.roles and (stage is None or stage in row.stages))
    sections = [f'Role: {role.value}.', _ROLE[role]]
    if role != InsightRole.SOLVER:
        sections.append(_STRUCTURED_OUTPUT_CONTRACT)
    if task is not None and role in _SV:
        sections.append(f'Task: {task.value}. {_TASK[task]}')
    sections.extend(f'[{row.principle_id}] {row.guidance}' for row in selected)
    text = '\n\n'.join(sections)
    return CompiledPrompt(text, VERSION, hashlib.sha256(text.encode()).hexdigest(),
                          tuple(row.principle_id for row in selected), selected)
