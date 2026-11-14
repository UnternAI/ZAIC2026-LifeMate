import asyncio
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import authored_regrade_rc2 as rg
import authored_reply_pass as rp
import authored_think_pass as tp
import authored_think_stage as st
from authored_action_only_rows import split_row


def key(case: str, step: int) -> str:
    return f"datagen:run_a:{case}:asr:s{step}"


class FakeClock:
    def __init__(self):
        self.now, self.slept = 0.0, []

    def __call__(self):
        return self.now

    async def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_width_is_one_flag_over_chunk_processes():
    assert st.layout(16, 10) == (4, 4)
    assert st.layout(16, 1) == (1, 16)
    assert st.layout(5, 3) == (2, 3)
    assert st.layout(1, 7) == (1, 1)


def test_existing_pass_defaults_are_unchanged():
    import inspect

    sig = inspect.signature(tp.real_run)
    assert all(p.default in (None, 0) for name, p in sig.parameters.items() if name != "args")
    assert inspect.signature(tp.solve_item).parameters["offset"].default == 0
