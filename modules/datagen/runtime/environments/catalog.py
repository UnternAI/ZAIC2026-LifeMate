from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from typing import Sequence

from modules.datagen.contracts.episodes.work import LiveEnv
from modules.datagen.runtime.environments import audit_guard
from modules.datagen.world.appspec import AppSpec
from modules.datagen.world.catalog_form import CatalogForm
from modules.datagen.world.rename import AliasedSession, RenameMap
from modules.datagen.world import scored_hash
from modules.datagen.world.runtime import WorldRuntime
from modules.datagen.world.state import WorldSpec

SYS_APP = "sys"


class CatalogRuntime(WorldRuntime):


    synth_hash: str | None = None


    temporal_spoken: bool = False


    def _refresh(self) -> None:
        system = [app for app in self._train["apps"] if app["id"] == SYS_APP]
        others = [app for app in self._train["apps"] if app["id"] != SYS_APP]
        self.catalog = {
            "apps": [
                *others,
                *(self.catalog_entry(app) for app in self._apps.values()),
                *system,
            ]
        }

    def register(self, apps) -> None:
        super().register(apps)
        self._refresh()

    def spec_of(self, app_id: str) -> AppSpec | None:
        compiled = self._apps.get(app_id)
        return compiled.spec if compiled is not None else None

    def catalog_for(self, installed: Sequence[str]) -> dict:
        by_id = {app["id"]: app for app in self.catalog["apps"]}
        missing = [app_id for app_id in installed if app_id not in by_id]
        if missing:
            raise KeyError(f"apps not in the catalog: {missing}")
        apps = [by_id[app_id] for app_id in installed if app_id != SYS_APP] + [
            by_id[SYS_APP]
        ]
        return copy.deepcopy({"apps": apps})

    def tool_map(self, installed: Sequence[str]) -> dict[str, dict]:
        return {
            tool["name"]: tool
            for app in self.catalog_for(installed)["apps"]
            for tool in app["tools"]
        }

    def train_env(self, sample_id: str) -> LiveEnv:
        from common.env import new_env

        return TrainEnv(new_env("train", sample_id))

    def synth_env(
        self, sid: str, world: WorldSpec, installed: Sequence[str]
    ) -> LiveEnv:
        catalog = self.catalog_for(installed)
        tools = [
            tool["name"]
            for app in catalog["apps"]
            if app["id"] != SYS_APP
            for tool in app["tools"]
        ]
        session = self.zt.Session(
            sid, copy.deepcopy(world.entry(installed, tools)), catalog
        )
        session._catalog_form = self.catalog_form
        if self.synth_hash != scored_hash.POLICY:
            return session
        free = scored_hash.free_text_by_app(
            self._apps[name].spec for name in installed if name in self._apps
        )
        return scored_hash.ScoredSession(session, free, self.zt.state_hash)

    def alias_env(self, sample_id: str, rmap: RenameMap) -> LiveEnv:
        return AliasedSession(self.train_env(sample_id), rmap)

    def state_hash(self, state: dict) -> str:
        return self.zt.state_hash(state)


class TrainEnv:


    def __init__(self, inner: LiveEnv):
        self._inner = inner

    def validate(self, name: str, arguments: dict | None = None) -> dict:
        return self._inner.validate(name, arguments)

    def call(self, name: str, arguments: dict | None = None) -> dict:
        return self._inner.call(name, arguments)

    def get_tool_calls(self) -> list[dict]:
        return self._inner.get_tool_calls()

    def get_state_hash(self) -> str:
        return self._inner.get_state_hash()

    def export_initial_entry(self) -> dict:

        if self._inner.get_tool_calls():
            raise ValueError("initial TRAIN snapshot requires a fresh environment")
        return {
            "_meta": {
                "question_id": self._inner.sample_id,
                "current_time": self._inner.now,
                "tools": sorted(self._inner.allowed),
                "source_initial_state_hash": self._inner.get_state_hash(),
            },
            **copy.deepcopy(self._inner.get_state()),
        }


_runtime: CatalogRuntime | None = None


def get_runtime(*, catalog_form: CatalogForm = "legacy") -> CatalogRuntime:
    global _runtime
    if _runtime is None or _runtime.catalog_form != catalog_form:
        _runtime = CatalogRuntime(catalog_form=catalog_form)
    return _runtime
