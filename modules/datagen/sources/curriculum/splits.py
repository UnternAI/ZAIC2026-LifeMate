from __future__ import annotations

import hashlib
import inspect
import re
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from modules.datagen.contracts.native import ArtifactRef
from modules.datagen.contracts.native import GateResult
from modules.datagen.contracts.native import canonical_bytes
from modules.datagen.contracts.native import canonical_hash
from modules.datagen.runtime.paths import REPO

GATE = "LINEAGE"
LAO_GOLD = "lao_gold"


@dataclass(frozen=True)
class Splits:
    allowed_ids: frozenset[str]
    excluded: dict[
        str, frozenset[str]
    ]
    excluded_apps: frozenset[str]
    exclusions_hash: str

    @property
    def excluded_ids(self) -> frozenset[str]:
        return (
            frozenset().union(*self.excluded.values()) if self.excluded else frozenset()
        )


def read_id_list(path: str | Path) -> list[str]:

    p = Path(path)
    return (p if p.is_absolute() else REPO / p).read_text(encoding="utf-8").split()


def build_splits(cfg: Any, samples: Sequence[dict] | None = None) -> Splits:

    if samples is None:
        from common.env import load_samples

        samples = load_samples("train")
    excluded = {rel: frozenset(read_id_list(rel)) for rel in cfg.splits.exclude_ids}
    apps = frozenset(a for rel in cfg.splits.exclude_apps for a in read_id_list(rel))
    excluded[LAO_GOLD] = frozenset(s["id"] for s in samples if gold_apps(s) & apps)
    banned = frozenset().union(*excluded.values())
    allowed = frozenset(s["id"] for s in samples) - banned
    digest = canonical_hash(
        {
            "excluded": {k: sorted(v) for k, v in excluded.items()},
            "apps": sorted(apps),
            "dev_synth_app_frac": cfg.splits.dev_synth_app_frac,
        }
    )
    return Splits(
        allowed_ids=allowed,
        excluded=excluded,
        excluded_apps=apps,
        exclusions_hash=digest,
    )


@lru_cache(maxsize=1)
def _checker_hash() -> str:
    return hashlib.sha256(inspect.getsource(lineage_gate).encode("utf-8")).hexdigest()


def shown_apps(case: Any) -> list[str]:

    pub = case.public
    ids = [a["id"] for a in pub.catalog.get("apps", [])] + list(
        pub.context.get("installed_apps") or {}
    )
    return sorted(set(ids) | set(case.env.installed))


_WORD = re.compile(r"\w+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


class NgramIndex:


    def __init__(self, texts: Iterable[str], n: int = 8):
        self.n = n
        self.grams = {g for t in texts for g in self._grams(t)}

    def _grams(self, text: str) -> set[tuple[str, ...]]:
        w = _words(text)
        return {tuple(w[i : i + self.n]) for i in range(len(w) - self.n + 1)}

    def hits(self, text: str) -> list[str]:
        return sorted(" ".join(g) for g in self._grams(text) if g in self.grams)
