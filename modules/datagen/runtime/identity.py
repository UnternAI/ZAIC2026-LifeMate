from __future__ import annotations

import hashlib

import numpy as np


def plan_id(recipe_digest: str, case: str, cell_key: str, idx: int) -> str:

    return hashlib.sha1(
        f"{recipe_digest}|{case}|{cell_key}|{idx}".encode()
    ).hexdigest()[:20]


def attempt_id(plan_id: str, track: str, rung: int, k: int) -> str:

    return f"{plan_id}.{track}.r{rung}.k{k}"


def rng_for(plan_id: str, purpose: str) -> np.random.Generator:

    seed = int(hashlib.sha256(f"{plan_id}|{purpose}".encode()).hexdigest()[:16], 16)
    return np.random.Generator(np.random.PCG64(seed))
