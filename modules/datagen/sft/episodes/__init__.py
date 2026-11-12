from __future__ import annotations

from modules.datagen.runtime.storage.readonly import readonly_uri

import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Iterable
from typing import Literal

from modules.datagen.runtime.storage.episode_store.blobs import BlobStore
from modules.datagen.runtime.paths import RunDir
from modules.datagen.contracts.episodes.work import DEV_SYNTH


class ExportError(RuntimeError):
    ...


def read_jsonl(path: Path) -> list[dict]:

    if not path.exists():
        return []
    return [
        json.loads(x)
        for x in path.read_text(encoding="utf-8").splitlines()
        if x.strip()
    ]


def last_by(rows: Iterable[dict], key: Any) -> list[dict]:

    out: dict[Any, dict] = {}
    for r in rows:
        out[key(r)] = r
    return list(out.values())


def write_jsonl(path: Path, rows: Iterable[dict]) -> int:

    lines = [json.dumps(r, ensure_ascii=False) for r in rows]
    write_text(path, "".join(x + "\n" for x in lines))
    return len(lines)


def sql(path: Path, query: str, *args: Any) -> list[tuple]:

    db = sqlite3.connect(readonly_uri(path), uri=True)
    try:
        return db.execute(query, args).fetchall()
    finally:
        db.close()


@dataclass
class Accepted:


    slots: dict[str, dict] = field(
        default_factory=dict
    )
    dev_synth: set[str] = field(
        default_factory=set
    )

    def keeps(self, plan_id: str, selected: set[str] | None = None) -> bool:
        return (
            plan_id in self.slots
            and plan_id not in self.dev_synth
            and (selected is None or plan_id in selected)
        )


RESCUE_REF = (
    "rescue|"
)


def case_shas(source_ref: str, fields: dict) -> list[str]:

    shas = list((fields.get("case_blobs") or {}).values())
    if source_ref.startswith(RESCUE_REF):
        shas.append(source_ref.split("|")[1])
    return shas


Admission = Literal["ledger", "candidate"]
CANDIDATE_REASON = "candidate_requires_release_evidence"


def is_candidate(disposition: str | None, reasons: Any, fields: dict) -> bool:

    codes = json.loads(reasons) if isinstance(reasons, str) else list(reasons or ())
    return (
        disposition == "blocked_infra"
        and CANDIDATE_REASON in codes
        and (fields.get("native_outcome") or {}).get("disposition") == "accepted"
    )


def admitted(disposition: str | None, reasons: Any, fields: dict, admit: Admission) -> bool:

    if admit not in ("ledger", "candidate"):
        raise ValueError(f"unknown admission {admit!r}")
    return disposition == "accepted" or (
        admit == "candidate" and is_candidate(disposition, reasons, fields)
    )


def load_tok(cfg: Any) -> object:

    import modules.datagen.runtime.episode.rows as rows
    from modules.datagen.runtime.episode.adapter import render_spec

    return rows.load_tokenizer(render_spec(cfg, "text", "train").tokenizer_path())
