from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

from modules.datagen.contracts.native import canonical_hash

SLOT = re.compile(r"^w\d+\.b\d+$")


class DistractorError(ValueError):
    ...


def load(path: str | Path | None, family_id: str) -> dict[str, tuple[str, ...]]:

    if not path:
        return {}
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise DistractorError(f"{path}: expected an object keyed by family id")
    entry = doc.get(family_id) or {}
    if not isinstance(entry, dict):
        raise DistractorError(f"{path}: {family_id!r} must map slot keys to lists of app ids")
    out: dict[str, tuple[str, ...]] = {}
    for slot, apps in entry.items():
        if not SLOT.match(str(slot)):
            raise DistractorError(f"{path}: {family_id}: {slot!r} is not a slot key (w<W>.b<B>)")
        if not isinstance(apps, list) or not all(isinstance(a, str) and a for a in apps):
            raise DistractorError(f"{path}: {family_id}.{slot}: expected a list of app ids")
        if len(set(apps)) != len(apps):
            raise DistractorError(f"{path}: {family_id}.{slot}: an app is listed twice")
        out[str(slot)] = tuple(apps)
    return out


def bound(entry: dict[str, tuple[str, ...]], slots: Iterable[str] | None = None) -> dict[str, list[str]]:

    keep = None if slots is None else set(slots)
    return {s: list(apps) for s, apps in sorted(entry.items()) if apps and (keep is None or s in keep)}


def digest(entry: dict[str, tuple[str, ...]], slots: Iterable[str] | None = None) -> str | None:

    part = bound(entry, slots)
    return canonical_hash({"authored_distractors": part}) if part else None


def check(apps: Iterable[str], train_app_ids: Iterable[str], family_app_ids: Iterable[str], where: str) -> None:

    train, own = set(train_app_ids), set(family_app_ids)
    bad = [a for a in apps if a == "sys" or a not in train or a in own]
    if bad:
        raise DistractorError(f"{where}: not train apps that can be installed as distractors: {sorted(bad)}")
