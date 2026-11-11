from copy import deepcopy
import hashlib
import json
from types import SimpleNamespace as NS

import pytest

from modules.datagen.sources.train_repair import prepare


def test_source_snapshot_drift_blocks_preparation(tmp_path):
    labels, selection = inputs(tmp_path)
    labels.write_bytes(labels.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="snapshot"):
        prepare(selection, labels, tmp_path / "packet", agent=Agent())
    assert not (tmp_path / "packet").exists()


def test_output_cannot_enter_environment_directory(tmp_path):
    labels, selection = inputs(tmp_path)
    with pytest.raises(ValueError, match="environment"):
        prepare(
            selection, labels, tmp_path / "invented_environment/derived", agent=Agent()
        )
    assert not (tmp_path / "invented_environment").exists()
