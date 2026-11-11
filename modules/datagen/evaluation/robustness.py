from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Mapping
from copy import deepcopy
import hashlib
import json
import random
import re
import unicodedata


def catalog_signature(catalog: dict) -> str:

    normalized = deepcopy(catalog)
    apps = normalized["apps"]
    identities = [app["id"] for app in apps]
    names = [tool["name"] for app in apps for tool in app["tools"]]
    if len(identities) != len(set(identities)) or len(names) != len(set(names)):
        raise ValueError("duplicate app or tool identity")
    for app in apps:
        app["tools"].sort(key=lambda tool: tool["name"])
    apps.sort(key=lambda app: app["id"])

    payload = json.dumps(
        normalized,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def permute_catalog(catalog: dict, seed: int) -> dict:

    signature = catalog_signature(catalog)
    result = deepcopy(catalog)
    rng = random.Random(seed)
    rng.shuffle(result["apps"])
    for app in result["apps"]:
        rng.shuffle(app["tools"])
        for tool in app["tools"]:
            properties = tool.get("parameters", {}).get("properties")
            if isinstance(properties, dict):
                items = list(properties.items())
                rng.shuffle(items)
                tool["parameters"]["properties"] = dict(items)
    if catalog_signature(result) != signature:
        raise ValueError("presentation permutation changed catalog semantics")
    return result


def _surface(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def audit_asr_packet(packet: str | None, *, clean_text: str | None = None) -> dict:

    unknown = {
        "status": "unknown",
        "hypotheses": {},
        "hypotheses_disagree": None,
        "changed_from_clean": None,
        "semantic_recoverability": "not_assessed",
    }
    if not isinstance(packet, str):
        return unknown
    match = re.fullmatch(
        r"\s*<user_speech>\s*\n(.*?)\n</user_speech>\s*", packet, flags=re.S
    )
    if match is None:
        return unknown
    hypotheses = {}
    metadata_seen = False
    for line in match.group(1).splitlines():
        if not line.strip():
            continue
        name, separator, value = line.partition(":")
        if not separator:
            return unknown
        name, value = name.strip(), value.strip()
        if name == "diff":
            if metadata_seen:
                return unknown
            metadata_seen = True
            continue
        if (
            name not in ("main", "alt_plain", "alt_whisper")
            or name in hypotheses
            or not value
            or "<user_speech" in value
            or "</user_speech" in value
        ):
            return unknown
        hypotheses[name] = value
    if "main" not in hypotheses:
        return unknown
    surfaces = {_surface(value) for value in hypotheses.values()}
    return {
        "status": "observed",
        "hypotheses": hypotheses,
        "hypotheses_disagree": len(surfaces) > 1,
        "changed_from_clean": (
            any(value != _surface(clean_text) for value in surfaces)
            if isinstance(clean_text, str)
            else None
        ),
        "semantic_recoverability": "not_assessed",
    }


def audit_asr_coverage(rows: Iterable[Mapping]) -> dict:

    counts = dict(
        planned=0,
        preflight_rejected=0,
        eligible_observed=0,
        eligible_unknown=0,
        eligible_changed_from_clean=0,
        eligible_unchanged_from_clean=0,
        eligible_clean_reference_unknown=0,
        eligible_hypotheses_disagree=0,
    )
    seen = set()
    for row in rows:
        key = row["key"]
        if key in seen or type(row["eligible"]) is not bool:
            raise ValueError(
                "ASR audit needs unique keys and explicit boolean eligibility"
            )
        seen.add(key)
        counts["planned"] += 1
        observation = audit_asr_packet(
            row.get("packet"), clean_text=row.get("clean_text")
        )
        if not row["eligible"]:
            counts["preflight_rejected"] += 1
        elif observation["status"] == "unknown":
            counts["eligible_unknown"] += 1
        else:
            counts["eligible_observed"] += 1
            counts["eligible_hypotheses_disagree"] += int(
                observation["hypotheses_disagree"]
            )
            change = observation["changed_from_clean"]
            field = (
                "eligible_clean_reference_unknown"
                if change is None
                else "eligible_changed_from_clean"
                if change
                else "eligible_unchanged_from_clean"
            )
            counts[field] += 1
    return {**counts, "semantic_recoverability": "not_assessed"}
