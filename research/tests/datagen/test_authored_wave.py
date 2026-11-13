from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from modules.datagen.agents import authored as stations
from modules.datagen.contracts.episodes.gen import AppSpecGen
from modules.datagen.contracts.native import canonical_hash
from modules.datagen.runtime import identity as ids
from modules.datagen.runtime.configuration import load_config
from modules.datagen.sft.episodes import split as export_split
from modules.datagen.sources.authored import check
from modules.datagen.sources.authored import feedback
from modules.datagen.sources.authored import flows as flow_lib
from modules.datagen.sources.authored import lints
from modules.datagen.sources.authored import tables
from modules.datagen.sources.authored.flows import FLOWS
from modules.datagen.sources.authored.flows import WAVE_FLOWS
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import FamilyDoc
from modules.datagen.sources.authored.pack import FlowDoc
from modules.datagen.sources.authored.pack import PackError
from modules.datagen.sources.authored.pack import ScenarioDoc
from modules.datagen.sources.authored.pack import declared_worlds
from modules.datagen.sources.authored.pack import dump
from modules.datagen.sources.authored.source import AuthoredFamiliesSource
from modules.datagen.sources.authored.tables import SLOT_TABLES
from modules.datagen.sources.authored.tables import WAVE_TABLES
from modules.datagen.sources.authored.tables import SlotPlan
from tests.datagen import authored_wave_fixture as wf
from tests.datagen.authored_fixture import authored_config
from tests.datagen.authored_fixture import edit_json
from tests.datagen.authored_fixture import write_pack

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
PREFIX = "twav"
APPS = wf.ids_of(PREFIX)


def codes(issues) -> list[str]:
    return [i.code for i in issues]


def specs() -> dict[str, AppSpecGen]:
    return {role: AppSpecGen.model_validate(spec) for role, spec in wf.app_specs(PREFIX).items()}


def flow_doc(key: str, change=None) -> FlowDoc:
    doc = copy.deepcopy(wf.flows(PREFIX)[key])
    if change:
        change(doc)
    return FlowDoc.model_validate(doc)


def scenario_doc(key: str, change=None) -> ScenarioDoc:
    doc = copy.deepcopy(wf.SCENARIOS[key])
    if change:
        change(doc)
    return ScenarioDoc.model_validate(doc)


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode()).hexdigest()


def wave_flow(key: str, change=None, **kw) -> list[str]:
    return codes(lints.wave_flow_issues(flow_doc(key, change), W1[key], specs(), **kw))


def test_every_fixture_flow_meets_its_wave_rules():
    for key in wf.WAVE_SLOTS:
        assert wave_flow(key) == [], key


def test_every_fixture_request_meets_its_wave_rules():
    for key in wf.WAVE_SLOTS:
        assert wave_request(key) == [], key


plan_script = _module("authored_wave_plan")
