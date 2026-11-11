from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache
from typing import Any
from typing import Sequence

from modules.datagen.contracts.native import GateResult
from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode import unknown


@lru_cache(maxsize=200_000)
def shingles(text: str) -> frozenset[tuple[str, ...]]:
    w = re.findall(r"\w+", text.lower())
    return frozenset(tuple(w[i : i + 3]) for i in range(max(1, len(w) - 2)))


def jaccard(a: frozenset, b: frozenset) -> float:
    return len(a & b) / max(1, len(a | b))


def best_match(text: str, corpus: Sequence[str]) -> float:
    s = shingles(text)
    return max((jaccard(s, shingles(c)) for c in corpus), default=0.0)


def near_dup_rate(texts: Sequence[str], threshold: float) -> tuple[float, int]:

    index: dict[tuple[str, ...], list[int]] = defaultdict(list)
    flagged = 0
    sets = [shingles(t) for t in texts]
    for i, s in enumerate(sets):
        cands = {j for sh in s for j in index.get(sh, ())}
        if any(jaccard(s, sets[j]) >= threshold for j in cands):
            flagged += 1
        for sh in s:
            index[sh].append(i)
    return (flagged / len(texts) if texts else 0.0), flagged


def near_dup_gate(case: Any, rollout: Any, ctx: GateCtx) -> GateResult:

    name, text = "NEAR_DUP", case.public.utterance.audio_text
    if not ctx.train_texts and not ctx.accepted_texts:
        return unknown(ctx, name, "no_reference_corpus", near_dup_gate)
    to_train, to_accepted = (
        best_match(text, ctx.train_texts),
        best_match(text, ctx.accepted_texts),
    )
    reasons = []
    if to_train >= ctx.cfg.neardup_train:
        reasons.append(f"near_train_{to_train:.2f}")
    if to_accepted >= ctx.cfg.neardup_accepted:
        reasons.append(f"near_accepted_{to_accepted:.2f}")
    return make_result(
        ctx,
        name,
        "fail" if reasons else "pass",
        reasons,
        {
            "case_id": case.case_id,
            "train": to_train,
            "accepted": to_accepted,
            "n_train": len(ctx.train_texts),
            "n_accepted": len(ctx.accepted_texts),
        },
        near_dup_gate,
        {
            "neardup_train": ctx.cfg.neardup_train,
            "neardup_accepted": ctx.cfg.neardup_accepted,
        },
    )
