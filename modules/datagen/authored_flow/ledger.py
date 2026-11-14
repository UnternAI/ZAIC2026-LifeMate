import json
import sqlite3
from pathlib import Path

from modules.datagen.contracts.authored_flow import AgentCallRecord, SlotRecord


class InfraError(RuntimeError):
    ...


class UncertainDelivery(InfraError):
    ...


class Ledger:


    def sent(self, record):
        with self.db:
            self.db.execute("INSERT INTO calls VALUES (?,?,NULL)", (record.op_key, record.model_dump_json()))


    def get(self, key):
        row = self.db.execute("SELECT value FROM steps WHERE op_key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def put(self, key, stage, value):
        wire = json.dumps(value, ensure_ascii=False)
        old = self.get(key)
        if old is not None and old != value:
            raise InfraError(f"immutable {stage} record conflicts: {key}")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO steps VALUES (?,?,?)", (key, stage, wire))

    def settle(self, record: SlotRecord):
        key = record.job.op_key("disposition", 0)
        wire = record.model_dump_json()
        SlotRecord.model_validate_json(wire)
        old = self.db.execute("SELECT record FROM slots WHERE op_key=?", (key,)).fetchone()
        if old and old[0] != wire:
            raise InfraError("slot already has a different disposition")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO slots VALUES (?,?)", (key, wire))

    def rate_event(self, kid, at, rate):
        with self.db:
            self.db.execute("INSERT INTO rate_events VALUES (?,?,?)", (kid, at, rate))

    def records(self):
        return [AgentCallRecord.model_validate_json(r[0]) for r in self.db.execute("SELECT record FROM calls")]

    def dispositions(self):
        return [SlotRecord.model_validate_json(r[0]) for r in self.db.execute("SELECT record FROM slots")]

    def close(self):
        self.db.close()
