from __future__ import annotations

import json
from pathlib import Path

from .types import ASK_TOOL, Sample

APP_FIELDS = ("id", "name_vi", "group", "description")


class Catalog(dict):
    """`dict[str, dict]` so contract renderers and parsers can read specs directly; helpers add typed lookups.
    `app_info` is ours, not an organiser field."""

    @classmethod
    def from_apps(cls, apps: list[dict]) -> "Catalog":
        out = cls()
        for app in apps:
            info = {k: app[k] for k in APP_FIELDS if k in app}
            for tool in app["tools"]:
                out[tool["name"]] = {**tool, "app_info": info}
        return out

    @classmethod
    def from_file(cls, path: Path) -> "Catalog":
        return cls.from_apps(json.loads(Path(path).read_text(encoding="utf-8"))["apps"])

    @classmethod
    def from_split(cls, split: str) -> "Catalog":
        from common.env import data_root

        return cls.from_file(data_root() / split / f"{split}_tools_catalog.json")

    def kind(self, name: str) -> str | None:
        return self.get(name, {}).get("kind")

    def fuzzy_args(self, name: str) -> frozenset[str]:
        """Arguments the schema marks `x-match: fuzzy` (free text compared by similarity, not equality)."""
        props = (self.get(name, {}).get("parameters") or {}).get("properties") or {}
        return frozenset(k for k, v in props.items() if isinstance(v, dict) and v.get("x-match") == "fuzzy")

    def with_tool(self, spec: dict) -> "Catalog":
        self[spec["name"]] = spec
        return self


def installed_tools(item: Sample) -> list[str]:
    """Tools of the sample's installed apps in catalog order, then the ask tool. No de-duplication (LB behaviour)."""
    names = [t for app in item["context"]["installed_apps"].values() for t in app["tools"]]
    return names + [ASK_TOOL]
