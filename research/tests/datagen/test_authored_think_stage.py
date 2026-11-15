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


class Recorded:
    def __init__(self, bodies):
        self.bodies = bodies

    def body(self, run, attempt_id, round_):
        return self.bodies.get((run, attempt_id, round_))


def test_the_plan_freezes_the_gate_and_the_history_order(tmp_path):
    default = st.plan_options(run_args(tmp_path))
    assert "--hidden-words" in default and default[-2:] == ["--history-order", "recorded"]
    assert st.plan_options(run_args(tmp_path, "--no-hidden-words")) != default
    assert st.plan_options(run_args(tmp_path, "--history-order", "canonical")) != default
    assert st.plan_options(run_args(tmp_path, "--rate-retries", "2")) == default


def folder_bytes(folder: Path) -> dict[str, bytes]:
    return {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def test_width_is_one_flag_over_chunk_processes():
    assert st.layout(16, 10) == [4, 4, 4, 4]
    assert st.layout(16, 1) == [16]
    assert st.layout(5, 3) == [3, 2]
    assert st.layout(10, 7) == [4, 3, 3]
    assert st.layout(1, 7) == [1] and st.layout(6, 7) == [3, 3] and st.layout(4, 0) == [4]
    assert all(sum(st.layout(w, n)) == w for w in range(1, 40) for n in range(0, 12))


def test_existing_pass_defaults_are_unchanged():
    import inspect

    sig = inspect.signature(tp.real_run)
    assert all(p.default in (None, 0) for name, p in sig.parameters.items() if name != "args")
    assert inspect.signature(tp.solve_item).parameters["offset"].default == 0
