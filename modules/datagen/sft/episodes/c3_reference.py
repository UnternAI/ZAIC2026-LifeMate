from __future__ import annotations

from pathlib import Path
from collections import Counter
from typing import Literal

from modules.datagen.contracts.native import (
    ArtifactRef,
    Contract,
    GateResult,
    canonical_hash,
)


class C3Admission(Contract):
    case_id: str
    attempt_id: str
    admission: Literal["strict", "gold_equivalent", "state_and_writes_equivalent", "rejected", "unknown"]
    gate: GateResult
    teacher_extra_optional_args: tuple[str, ...] = ()
    teacher_text_differs: tuple[str, ...] = ()
    solver_thinking_allowed: bool = False
    api_audit_required: bool = True
    solver_reads_added: int = 0
    solver_reads_skipped: int = 0
    solver_read_schedule_changed: bool = False
    gold_reads_expressible: bool = False
    fuzzy_min_token_f1: float | None = None
    fuzzy_review_under075: tuple[str, ...] = ()
