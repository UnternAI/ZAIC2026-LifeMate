from __future__ import annotations

import hashlib
from collections import Counter
from collections import defaultdict
from dataclasses import dataclass
from typing import Any
from typing import Mapping

from modules.datagen.sources.curriculum.cells import largest_remainder


@dataclass(frozen=True)
class Candidate:


    plan_id: str
    behaviour: str
    cell: str
    family: str | None
    sessions: int = 1


def slot_shares(c2: Any) -> dict[str, float]:

    mix = dict(c2.mix)
    act = mix["act_write"] - (mix["ask"] if c2.twins == "pair_ask" else 0.0)
    return {
        "act": max(0.0, act),
        "read_only": mix["read_only"],
        "ask": mix["ask"],
        "empty": mix["empty"],
    }


def _rank(seed: int, plan_id: str) -> str:
    return hashlib.sha256(f"{seed}|{plan_id}".encode()).hexdigest()


def _fits(c: Candidate, taken: Counter[str], cap: int) -> bool:
    return taken[c.family or c.plan_id] + c.sessions <= cap
