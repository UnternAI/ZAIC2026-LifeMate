from __future__ import annotations

import asyncio
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Literal

from workflows import Workflow, Context, step
from workflows.events import Event, StartEvent, StopEvent

from modules.datagen.contracts.authored_batch import BatchSpec, BatchReport, GateResult, ThinkRunStatus
from modules.datagen.authored_flow.audit import Ledger, Ask, default_ask, digest, op_key, judge_cases, read_cases
from modules.datagen.authored_flow.package import package, chunks, filter_package
from modules.datagen.authored_flow.gates import habit_gate
from modules.datagen.authored_flow.verdicts import verdicts

ROOT = Path(__file__).resolve().parents[4]


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def file_sha(path: Path) -> str:
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


class PackageEvent(Event):
    group: str
    folder: Path


class HabitGateEvent(PackageEvent):
    pass


class AuditEvent(PackageEvent):
    pass


class SelectEvent(PackageEvent):
    audit_file: Path
    unknown: list[dict]


class ThinkEvent(PackageEvent):
    pass


class UnionEvent(Event):
    group: str
    stage: str
    folder: Path
    unknown: list[dict] = []


class HandoverEvent(Event):
    folder: Path


class AuthoredBatchWorkflow(Workflow):


    def receipt(self, group: str, stage: str, input_sha: str, tag: str = ''):
        key = op_key(group, '*', stage, tag, self.version + ':' + input_sha, 0)
        r = self.ledger.get(key)
        if r and r['status'] == 'complete':
            data = json.loads(r['payload'])
            if all(Path(p).is_file() and file_sha(Path(p)) == sha for p, sha in data['files'].items()):
                return key, data
            raise ValueError(f'completed {stage} output changed; use a new output directory')
        if r and stage == 'think' and r['status'] == 'started':
            raise RuntimeError(f'{stage} delivery uncertain: reconcile subprocess before resuming {key}')
        return key, None

    def record(self, key, stage, input_sha, paths, **data):
        self.ledger.put(key, stage, input_sha, 'complete',
                        {'files': {str(p): file_sha(p) for p in paths}, 'version': self.version, **data})


    def stopped(self, stage: str):
        return STAGES.index(stage) >= STAGES.index(self.until)


    def require_receipt(self, group: str, stage: str, folder: Path):
        rows = self.ledger.db.execute('SELECT payload FROM operations WHERE stage=? AND status=?',
                                      (stage, 'complete')).fetchall()
        for row in rows:
            p = json.loads(row[0])
            if p.get('group') == group and p.get('folder') == str(folder) and p.get('version') == self.version:
                if p['files'] and all(Path(f).is_file() and file_sha(Path(f)) == sha for f, sha in p['files'].items()):
                    return
        raise ValueError(f'--from requires a valid ledger receipt for {group}/{stage}: {folder}')


    async def aclose(self):
        if hasattr(self.ask, 'aclose'):
            await self.ask.aclose()
        self.ledger.close()
