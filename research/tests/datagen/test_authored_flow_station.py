import asyncio
import json
import time
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from modules.datagen.authored_flow.station import FamilyCheckCoordinator, Family, habit_gate
from modules.datagen.authored_flow.ledger import InfraError
from modules.datagen.authored_flow import review_qwen as rq
from modules.datagen.contracts.authored_flow import SlotState, SlotJob, CheckResult


def test_shared_flow_defaults_use_its_checkout_and_interpreter():
    from modules.datagen.authored_flow import provider, station

    repo = Path(station.__file__).resolve().parents[3]
    assert station.DEFAULT_TREE == repo
    assert station.PY == sys.executable
    assert Path(provider.DEFAULT_ENV).parent == repo
