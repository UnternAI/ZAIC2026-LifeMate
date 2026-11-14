from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from modules.datagen.contracts.episodes.gen import AppSpecGen
from modules.datagen.contracts.episodes.gen import WorldGen
from modules.datagen.runtime.configuration import load_config
from modules.datagen.runtime.paths import CONFIGS
from modules.datagen.sources.authored import check
from modules.datagen.sources.authored import flows as flow_lib
from modules.datagen.sources.authored import known
from modules.datagen.sources.authored import lints
from modules.datagen.sources.authored import tables
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import FamilyDoc
from modules.datagen.sources.authored.pack import FlowDoc
from modules.datagen.sources.authored.pack import LinkDoc
from modules.datagen.sources.authored.pack import ScenarioDoc
from modules.datagen.sources.authored.source import AuthoredFamiliesSource
from modules.datagen.sources.authored.source import slot_of
from modules.datagen.sources.base import Rejection
from modules.datagen.world.state import WorldSpec
from tests.datagen.authored_fixture import STYLE
from tests.datagen.authored_fixture import R
from tests.datagen.authored_fixture import U
from tests.datagen.authored_fixture import _bp
from tests.datagen.authored_fixture import _cell
from tests.datagen.authored_fixture import _f
from tests.datagen.authored_fixture import _p
from tests.datagen.authored_fixture import _req
from tests.datagen.authored_fixture import _tool
from tests.datagen.authored_fixture import write_json


TOOL, PARAM = t_tool(known.FREE_TEXT, known.DATE_TIME)
TEXT, TIME = PARAM[known.FREE_TEXT], PARAM[known.DATE_TIME]
T_APP, T_COLLECTION = known.t_app(TOOL), known.T_TOOLS[TOOL].collection


def codes(report: dict) -> list[str]:
    return [i["code"] for i in report["issues"]]


def with_call(prefix: str, tool: str, args: dict, **flow_fields) -> dict:
    doc = mixed_flow(prefix)
    doc["blueprint"]["calls"][1] = {"tool": tool, "args": args}
    doc.update(flow_fields)
    return doc


def blueprints(src, ctx, row, fam, world, cell):
    installed = src._installed(ctx, row, fam)
    return asyncio.run(src._blueprints(ctx, row, fam, world, cell, installed)), installed


def test_an_update_tool_is_off_the_allow_list_and_the_list_holds_creates_only():
    tools = known.catalog_tools()
    for name, t in known.T_TOOLS.items():
        assert tools[name]["kind"] == "write"

    others = [n for n, s in tools.items() if known.t_app(n) in known.T_APPS and s["kind"] == "write" and not known.is_t_tool(n)]
    assert others and not any(known.is_t_tool(n) for n in others)
    assert all(known.call_issues(n, {}) == [("t_tool_not_allowed", known.call_issues(n, {})[0][1])] for n in others)
    assert known.catalog_issues() == []


def test_an_app_of_the_leave_out_set_is_refused(tmp_path, w1a_table):
    src, ctx, row, fam, world, cell = authored(tmp_path, "tmixl", mixed_flow("tmixl"))
    src._excluded_apps = frozenset({T_APP})
    got, installed = blueprints(src, ctx, row, fam, world, cell)
    assert T_APP not in installed
    assert isinstance(got, Rejection) and "blueprint:t_app_refused" in got.reasons
    (why,) = [i.message for i in src.feedback[row.source_ref] if i.code == "t_app_refused"]
    assert T_APP in why
    own = {a.spec.id for a in fam.apps}
    assert known.app_refusal(T_APP, ctx.rt.train_app_ids, own, "x", excluded={T_APP})
    assert known.app_refusal(T_APP, ctx.rt.train_app_ids, own, "x") is None


def _on_and_off(tmp_path: Path, monkeypatch, make_cfg) -> tuple[dict, dict]:
    on = check.check_pack(make_cfg(), tmp_path / "on")
    with monkeypatch.context() as mp:
        mp.setattr(flow_lib.Flow, "calls_t", property(lambda self: False))
        off = check.check_pack(make_cfg(), tmp_path / "off")
    assert _outputs(tmp_path / "on") == _outputs(tmp_path / "off")
    assert {k: v for k, v in on.items() if k != "report"} == {k: v for k, v in off.items() if k != "report"}
    return on, off


def doc_of(prefix: str, change=None) -> FlowDoc:
    doc = mixed_flow(prefix)
    if change:
        change(doc["blueprint"]["calls"], doc)
    return FlowDoc.model_validate(doc)


MSG_TOOL, MSG_TEXT = next((t, p) for t, p in known.MESSAGE_TEXTS if known.required(t) == {p})
