import json
from decimal import Decimal

import pytest
from gates_fixtures import act_rollout

from lmgen.config import RecipeIdentity, load_config
from lmgen.contracts import canonical_bytes
from lmgen.ledger.blobs import BlobStore
from lmgen.ledger.db import Ledger
from lmgen.paths import CONFIGS, run_dir
from lmgen.providers.base import ChatResponse, TokenUsage
from lmgen.report.batch import build_report
from lmgen.report.html import render_html
from lmgen.schemas.persist import AttemptRow, PlanRowRecord

H = "b" * 64


def recipe():
    return RecipeIdentity(config_hash=H, code_hash=H, vendor_pins_hash=H, tokenizer_hash=H, zaic_tools_hash=H,
                          renderer_hash=H, gate_hash=H, exclusions_hash=H, denylist_hash=H, seed=1, served_models={})


def test_report_thresholds_come_from_config(fixture_run):
    cfg, rd = fixture_run
    loose = load_config(CONFIGS / "base.yaml", overrides={"run": {"out_root": str(rd.root.parent)}, "gates": {"tvd_max": 1.0}})
    rep = build_report(rd, loose, None, train_mix={"act": 1.0, "ask": 0.0, "empty": 0.0})
    gates = {g["name"]: g["status"] for g in rep["batch_gates"]}
    assert gates["TVD_MIX"] == "pass"
