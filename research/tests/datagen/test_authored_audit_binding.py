import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path.insert(0, str(SCRIPTS))
import authored_audit_digest as digest
import authored_audit_chunks as chunks
import authored_audit_merge as merge


def test_workflow_rejects_changed_lenses():
    result = run_workflow({'files': [], 'lenses': ['sound', 'sound']})
    assert 'error' in result and 'lenses' in result['error']
