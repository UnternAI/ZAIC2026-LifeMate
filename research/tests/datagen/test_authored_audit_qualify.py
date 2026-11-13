from __future__ import annotations

import importlib.util
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from authored_audit_chunks import PROTOCOL, source_binding

SPEC = importlib.util.spec_from_file_location("audit_qualify", ROOT / "scripts/authored_audit_qualify.py")
assert SPEC and SPEC.loader
qualifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(qualifier)


def test_complete_bound_independent_audit_qualifies(audit):
    report = qualifier.qualify(audit["snapshot"], "set")
    assert report["qualified"] is True
    assert report["counts"] == {"ok": 2, "reject": 0, "unsure": 0}
    assert report["calls"] == 2
