from __future__ import annotations
import hashlib
import json
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime,timedelta
from .models import canonical,now

class Conflict(ValueError):pass

class Ledger:

    def close(self):
        if self.db:self.db.close();self.db=None

    def _append(self,e):
        if not all(e.get(x) for x in ('idempotency_key','type','family_id'))or not isinstance(e.get('payload'),dict):raise ValueError('event envelope incomplete')
        b=canonical(e).decode();old=self.db.execute('SELECT seq,body FROM events WHERE key=?',(e['idempotency_key'],)).fetchone()
        if old:
            if old[1]!=b:raise Conflict('idempotency key has different payload')
            return old[0]
        last=self.db.execute('SELECT hash FROM events ORDER BY seq DESC LIMIT 1').fetchone();prev=last[0] if last else ''
        h=hashlib.sha256(prev.encode()+b.encode()).hexdigest()
        return self.db.execute('INSERT INTO events(key,body,hash,previous_hash) VALUES(?,?,?,?)',(e['idempotency_key'],b,h,prev)).lastrowid

    def append(self,event):
        self.db.execute('BEGIN IMMEDIATE')
        try:r=self._append(event);self.db.execute('COMMIT');return r
        except BaseException:self.db.execute('ROLLBACK');raise

    def import_events(self,events):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            ids=[self._append(e)for e in events];self.db.execute('COMMIT');return {'sequences':ids,'state_version':self.project()['state_version']}
        except BaseException:self.db.execute('ROLLBACK');raise

    def events(self,after=0):
        return [dict(json.loads(b),ledger_seq=s,event_hash=h,previous_event_hash=p)for s,b,h,p in self.db.execute('SELECT seq,body,hash,previous_hash FROM events WHERE seq>? ORDER BY seq',(after,))]


    def reconcile_lease(self,reservation_id,status,evidence_hash):
        if status not in {'completed','cancelled'}or not isinstance(evidence_hash,str)or len(evidence_hash)!=64:raise ValueError('reconciliation evidence/status required')
        self.db.execute('BEGIN IMMEDIATE')
        try:
            row=self.db.execute('SELECT body,status FROM leases WHERE id=?',(reservation_id,)).fetchone()
            if not row:raise ValueError('unknown reservation')
            body=json.loads(row[0])
            if row[1]in {'completed','cancelled'}:
                if row[1]!=status:raise Conflict('closed reservation cannot change disposition')
            else:
                self.db.execute('UPDATE leases SET status=? WHERE id=?',(status,reservation_id))
                self._append({'idempotency_key':'lease_end:'+reservation_id,'type':'lease_reconciled','family_id':body['blueprint_hash'],'payload':{**body,'status':status,'evidence_hash':evidence_hash}})
            self.db.execute('COMMIT');return status
        except BaseException:self.db.execute('ROLLBACK');raise
