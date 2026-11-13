import json
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

import modules.datagen.sources.asr.authored as asr_authored
from modules.datagen.sources.authored import check
from modules.datagen.sources.authored.check import check_pack
from modules.datagen.sources.authored.check import path_values
from modules.datagen.sources.authored.check import xref_other_app
from modules.datagen.sources.authored.pack import STAGES
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import PackError
from modules.datagen.sources.authored.pack import PackIssue
from modules.datagen.sources.authored.source import AuthoredFamiliesSource
from modules.datagen.sources.synthetic import make_source
from tests.datagen.authored_fixture import SCENARIOS
from tests.datagen.authored_fixture import SLOTS
from tests.datagen.authored_fixture import FakeAuthoredChannel
from tests.datagen.authored_fixture import authored_config
from tests.datagen.authored_fixture import edit_json
from tests.datagen.authored_fixture import ids_of
from tests.datagen.authored_fixture import write_pack

PREFIX = "tchk"
APPS = ids_of(PREFIX)


def run(tmp_path, root, name="check", **fields):
    return check_pack(authored_config(root, **fields), tmp_path / name)


def issue_codes(report):
    return {(i["stage"], i["code"]) for i in report["issues"]}


def test_a_pack_at_the_apps_stage_is_checked_and_sealed_at_that_stage(tmp_path):
    root = write_pack(tmp_path / "pack", PREFIX, stage="apps")
    rep = run(tmp_path, root)
    assert rep["ok"] and rep["sealed"] and rep["stage"] == "apps"
    assert not rep["stages"]["flows"]["ran"]
    assert AuthoredPack.load(root).manifest.stage == "apps"
