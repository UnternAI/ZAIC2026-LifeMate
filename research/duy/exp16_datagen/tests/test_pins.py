import subprocess
import sys
from pathlib import Path

import pytest

from lmgen import pins
from lmgen.config import load_config


def test_tri_root_env_override(monkeypatch, tmp_path):
    monkeypatch.setenv("LMGEN_TRI_ROOT", str(tmp_path))
    assert pins.tri_root() == tmp_path.resolve()
