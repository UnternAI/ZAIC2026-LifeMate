from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from .models import GATES, canonical
from .ledger import Ledger


class Job(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    id: str = Field(min_length=1)
    family_id: str = Field(min_length=1)
    payload: dict[str, Any]


class Result(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)
    status: Literal['failed', 'unknown', 'verified', 'exported']
    certificate_hash: str | None = None
    source_hash: str | None = None
    detail: str = ''


class PreModelTransient(Exception):
    ...


class ExecPool:

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.execute('PRAGMA busy_timeout=30000')
        return db

    def enqueue(self, job: Job):
        job = Job.model_validate(job)
        body = canonical(job.model_dump()).decode()
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old = db.execute('SELECT body FROM exec_pool_jobs WHERE id=?', (job.id,)).fetchone()
            if old and old[0] != body:
                db.rollback(); raise ValueError('job id reused with different payload')
            if not old:
                db.execute('INSERT INTO exec_pool_jobs(id,body,status) VALUES(?,?,?)', (job.id, body, 'queued'))
            db.commit()

    def set_stopped(self, stopped: bool):
        with self._connect() as db:
            db.execute('UPDATE exec_pool_control SET stopped=? WHERE id=1', (int(stopped),))

    def status(self, job_id):
        with self._connect() as db:
            row = db.execute('SELECT status FROM exec_pool_jobs WHERE id=?', (job_id,)).fetchone()
            return ('parked' if row[0] == 'orphaned' else row[0]) if row else None


    def exported_count(self):
        with self._connect() as db: return len(self._exports(db))


    def reconcile_orphan(self, job_id, evidence):

        if not isinstance(evidence, str) or not evidence.strip():
            raise ValueError('reconciliation evidence required')
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute("SELECT token FROM exec_pool_jobs WHERE id=? AND status='orphaned'", (job_id,)).fetchone()
            if not row:
                db.rollback(); raise ValueError('job is not an orphan')
            db.execute("UPDATE exec_pool_jobs SET status='parked' WHERE id=?", (job_id,))
            db.execute('INSERT INTO exec_pool_attempt_events(job_id,token,kind,body) VALUES(?,?,?,?)', (job_id,row[0],'reconciled',canonical({'evidence': evidence}).decode()))
            db.commit()


    def _finish(self, job, token, result, transient=False):
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT status,token,attempts FROM exec_pool_jobs WHERE id=?', (job.id,)).fetchone()
            if not row or row[:2] != ('leased', token): db.rollback(); return
            if transient: state = 'queued' if row[2] < self.max_attempts else 'failed'
            elif result.status == 'exported': state = 'completed' if (job.family_id, result.certificate_hash, result.source_hash) in self._exports(db) else 'parked'
            elif result.status == 'failed': state = 'failed'
            else: state = 'parked'
            db.execute('UPDATE exec_pool_jobs SET status=? WHERE id=?', (state,job.id))
            db.execute('INSERT INTO exec_pool_attempt_events(job_id,token,kind,body) VALUES(?,?,?,?)', (job.id,token,state,result.model_dump_json()))
            db.commit()

    def _execute(self, processor, lease):
        job, token = lease
        try:
            result = Result.model_validate(processor(job))
            self._finish(job, token, result)
        except PreModelTransient as exc:
            self._finish(job, token, Result(status='failed', detail=str(exc)), transient=True)
        except Exception as exc:
            self._finish(job, token, Result(status='unknown', detail=type(exc).__name__))

    def run(self, processor):
        self.recover_expired()
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            pending = set()
            while True:
                while len(pending) < self.workers:
                    lease = self.lease()
                    if lease is None: break
                    pending.add(executor.submit(self._execute, processor, lease))
                if not pending: break
                _, pending = wait(pending, return_when=FIRST_COMPLETED)
        return self.exported_count()
