from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable
from typing import Mapping

from modules.datagen.contracts.native import canonical_hash

SLOT = re.compile(r"^w\d+\.b\d+$")
TAG = "distractor:"
GENERIC_APPS = 4


class DistractorError(ValueError):
    ...


def load(path: str | Path | None, family_id: str) -> dict[str, tuple[str, ...]]:

    if not path:
        return {}
    from modules.datagen.runtime.paths import REPO

    p = Path(path).expanduser()
    doc = json.loads((p if p.is_absolute() else REPO / p).read_text(encoding="utf-8"))
    if not isinstance(doc, dict):
        raise DistractorError(f"{path}: expected an object keyed by family id")
    if family_id not in doc:

        raise DistractorError(f"{path}: no entry for family {family_id!r}")
    entry = doc[family_id]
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


def check(
    apps: Iterable[str],
    train_app_ids: Iterable[str],
    family_app_ids: Iterable[str],
    where: str,
    excluded: Iterable[str] = (),
) -> None:

    train, own, out = set(train_app_ids), set(family_app_ids), set(excluded)
    bad = [a for a in apps if a == "sys" or a not in train or a in own or a in out]
    if bad:
        raise DistractorError(f"{where}: not train apps that can be installed as distractors: {sorted(bad)}")


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", text or "").lower())


def bigrams(text: str) -> set[str]:
    w = _words(text)
    return {f"{a} {b}" for a, b in zip(w, w[1:])}


def catalog_text(app: Mapping) -> str:

    return " . ".join([str(app.get("description") or ""), *(str(t.get("description") or "") for t in app.get("tools") or ())])


def generic_bigrams(apps: Iterable[Mapping]) -> frozenset[str]:

    seen: Counter = Counter()
    for app in apps:
        seen.update(bigrams(catalog_text(app)))
    return frozenset(b for b, n in seen.items() if n >= GENERIC_APPS)


def serves(app: Mapping, texts: Iterable[str], generic: frozenset[str] = frozenset()) -> list[str]:

    said = [" ".join(_words(t)) for t in texts]
    hits: list[str] = []
    name = " ".join(_words(str(app.get("name_vi") or "")))
    if name and any(f" {name} " in f" {t} " for t in said):
        hits.append(f"name:{name}")
    mine = bigrams(catalog_text(app)) - generic
    shared = set().union(*(set(bigrams(t)) for t in said)) & mine if said else set()
    return hits + sorted(shared)
