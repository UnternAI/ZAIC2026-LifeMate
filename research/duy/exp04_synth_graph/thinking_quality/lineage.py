from __future__ import annotations

from dataclasses import dataclass, fields
import hashlib
import json

_MAX_DEPTH = 32
_MAX_RECORDS = 10_000
_REQUIRED_FIELDS = (
    "schema_version", "complete", "recipe_hash", "source_train_ids",
    "source_apps", "app_aliases", "parent_records", "split_policy_hash",
)


@dataclass(frozen=True)
class LineagePolicy:
    allowed_train_ids: set[str]
    banned_train_ids: set[str]
    held_apps: set[str]
    trusted_recipe_hashes: set[str]

    def __post_init__(self) -> None:

        for field in fields(self):
            values = getattr(self, field.name)
            if not isinstance(values, (set, frozenset)):
                raise TypeError(f"{field.name} must be a set of nonempty strings")
            if any(not isinstance(value, str) or not value for value in values):
                raise ValueError(f"{field.name} must contain nonempty strings")
            object.__setattr__(self, field.name, frozenset(values))

    @property
    def digest(self) -> str:
        payload = {field.name: sorted(getattr(self, field.name)) for field in fields(self)}
        payload["schema_version"] = "lineage-policy/v1"
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _string_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) and item for item in value)


def verify_lineage(evidence: dict, policy: LineagePolicy) -> dict:

    policy_hash = policy.digest
    reasons: set[str] = set()
    active: set[int] = set()
    record_count = 0

    def visit(record: object, path: str, depth: int) -> None:
        nonlocal record_count
        if depth > _MAX_DEPTH:
            reasons.add(f"{path}:depth_limit_exceeded")
            return
        record_count += 1
        if record_count > _MAX_RECORDS:
            reasons.add(f"{path}:record_limit_exceeded")
            return
        if not isinstance(record, dict):
            reasons.add(f"{path}:record_invalid")
            return
        if id(record) in active:
            reasons.add(f"{path}:cycle_detected")
            return
        active.add(id(record))
        try:
            for key in _REQUIRED_FIELDS:
                if key not in record:
                    reasons.add(f"{path}:missing:{key}")
            if "schema_version" in record and record["schema_version"] != "lineage/v1":
                reasons.add(f"{path}:schema_version_invalid")
            if "complete" in record and record["complete"] is not True:
                reasons.add(f"{path}:lineage_incomplete")
            if "recipe_hash" in record:
                recipe = record["recipe_hash"]
                if not isinstance(recipe, str) or recipe not in policy.trusted_recipe_hashes:
                    reasons.add(f"{path}:recipe_untrusted")
            if "split_policy_hash" in record and record["split_policy_hash"] != policy_hash:
                reasons.add(f"{path}:split_policy_mismatch")
            if "source_train_ids" in record:
                source_ids = record["source_train_ids"]
                if not _string_list(source_ids):
                    reasons.add(f"{path}:source_train_ids_invalid")
                else:
                    for source_id in source_ids:
                        if source_id in policy.banned_train_ids:
                            reasons.add(f"{path}:source_id_banned:{source_id}")
                        elif source_id not in policy.allowed_train_ids:
                            reasons.add(f"{path}:source_id_not_allowed:{source_id}")
            apps: set[str] = set()
            if "source_apps" in record:
                if not _string_list(record["source_apps"]):
                    reasons.add(f"{path}:source_apps_invalid")
                else:
                    apps.update(record["source_apps"])
            if "app_aliases" in record:
                aliases = record["app_aliases"]
                if not isinstance(aliases, dict) or any(
                    not isinstance(origin, str) or not origin
                    or not isinstance(alias, str) or not alias
                    for origin, alias in aliases.items()
                ):
                    reasons.add(f"{path}:app_aliases_invalid")
                else:

                    apps.update(aliases)
                    apps.update(aliases.values())
            for app in apps & policy.held_apps:
                reasons.add(f"{path}:held_app:{app}")
            if "parent_records" in record:
                parents = record["parent_records"]
                if not isinstance(parents, list):
                    reasons.add(f"{path}:parent_records_invalid")
                else:
                    for index, parent in enumerate(parents):
                        visit(parent, f"{path}.parent_records[{index}]", depth + 1)
                        if record_count > _MAX_RECORDS:
                            break
        finally:
            active.remove(id(record))

    visit(evidence, "root", 0)
    return {"passed": not reasons, "reasons": sorted(reasons), "policy_hash": policy_hash}
