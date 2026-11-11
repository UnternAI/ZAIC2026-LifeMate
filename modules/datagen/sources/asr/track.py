from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING
from typing import Any

from modules.datagen.sources.asr.base import AsrCacheMiss
from modules.datagen.sources.base import Rejection
from modules.datagen.sources.base import case_asr_gates
from modules.datagen.sources.base import with_speech
from modules.datagen.contracts.episodes.work import CaseSpec

if TYPE_CHECKING:
    from modules.datagen.runtime.storage.episode_store.blobs import BlobStore


def asr_variant(
    case: CaseSpec, channel: Any, seed: int, *, blobs: BlobStore | None = None
) -> CaseSpec | Rejection:

    if case.author_sha and blobs is None:
        raise ValueError(
            f"{case.case_id}: a synthetic case needs `blobs` to read its must_say values"
        )
    try:
        public = with_speech(case.public, channel, seed)
    except AsrCacheMiss:
        return Rejection(("asr_cache_miss",), "unknown")
    variant = dataclasses.replace(case, public=public)
    gates = case_asr_gates(variant, "asr", blobs)
    bad = [g for g in gates.values() if g.status != "pass"]
    if not bad:
        return variant
    kind = "fail" if any(g.status == "fail" for g in bad) else "unknown"
    return Rejection(
        tuple(dict.fromkeys(code for g in bad for code in g.reason_codes)), kind
    )
