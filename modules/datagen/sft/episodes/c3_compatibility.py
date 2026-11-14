from __future__ import annotations

from modules.datagen.sft.episodes import ExportError


class CatalogIncompatibility(ExportError):
    def __init__(self, app_ids: list[str]):
        self.disposition = {
            "code": "c3:incompatible_catalogs",
            "app_ids": sorted(app_ids),
            "mergeable": False,
            "remedy": "scripts/c3_compatible_exports.py; export exactly one compatible partition",
        }
        import json

        super().__init__(json.dumps(self.disposition, sort_keys=True))


def app_entries(catalog: dict) -> dict[str, dict]:
    entries = {}
    for app in catalog["apps"]:
        if app["id"] == "sys":
            continue
        if app["id"] in entries and entries[app["id"]] != app:
            raise CatalogIncompatibility([app["id"]])
        entries[app["id"]] = app
    return entries


def conflicts(left: dict[str, dict], right: dict[str, dict]) -> list[str]:
    return sorted(k for k in left.keys() & right.keys() if left[k] != right[k])


def require_compatible(existing: dict[str, dict], catalog: dict) -> None:
    different = conflicts(existing, app_entries(catalog))
    if different:
        raise CatalogIncompatibility(different)


def partition_catalogs(catalogs: dict[str, dict]) -> dict:

    groups: list[dict] = []
    forms: list[dict[str, dict]] = []
    for case_id in sorted(catalogs):
        entries = app_entries(catalogs[case_id])
        for group, union in zip(groups, forms, strict=True):
            if not conflicts(union, entries):
                group["case_ids"].append(case_id)
                union.update(entries)
                break
        else:
            groups.append({"partition": len(groups), "case_ids": [case_id]})
            forms.append(dict(entries))
    cross = [
        {"left": i, "right": j, "app_ids": conflicts(forms[i], forms[j])}
        for i in range(len(groups)) for j in range(i + 1, len(groups))
    ]
    largest = min(groups, key=lambda g: (-len(g["case_ids"]), g["partition"])) if groups else None
    return {
        "disposition": "incompatible_catalogs" if len(groups) > 1 else "compatible",
        "mergeable": len(groups) <= 1,
        "input_cases": len(catalogs),
        "partitions": groups,
        "largest_partition": largest,
        "largest_partition_optimality": "deterministic_first_fit; maximum_not_proven",
        "cross_partition_conflicts": cross,
    }
