from __future__ import annotations

import fcntl
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import threading
from uuid import uuid4


from modules.datagen.contracts.core import (
    ArtifactRef,
    Usage,
    canonical_bytes,
    canonical_hash,
)
from modules.datagen.contracts.quota_diagnostic import (
    InteractiveDiagnosticRequest,
    QuotaDiagnosticPlan,
    QuotaDiagnosticReceipt,
)
from modules.datagen.runtime.providers.sse import response_object
from modules.datagen.runtime.transport import SDKCapture, send_sdk_once


def dispatches(db):
    _require(db)
    return tuple(
        QuotaDiagnosticReceipt.model_validate_json(row["receipt"])
        for row in db._conn.execute("SELECT receipt FROM dispatches ORDER BY rowid")
    )


def _save(db, receipt):
    raw = canonical_bytes(
        QuotaDiagnosticReceipt.model_validate_json(canonical_bytes(receipt))
    )
    db._conn.execute(
        "UPDATE dispatches SET receipt=? WHERE dispatch_id=?",
        (raw, receipt.dispatch_id),
    )
    db._conn.execute(
        "INSERT INTO events(dispatch_id,payload) VALUES(?,?)",
        (receipt.dispatch_id, raw),
    )


def _require_dispatch_window():
    if datetime.now(timezone.utc) >= datetime(2026, 11, 25, 16, tzinfo=timezone.utc):
        raise ValueError("Qwen4 preview/review expired; diagnostic dispatch forbidden")
