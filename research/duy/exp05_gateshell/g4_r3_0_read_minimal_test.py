from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import gs_common

from common.env import data_root, load_catalog
from tau2.data_model.message import ToolCall

import gates
import g2_read_paging_drop
import g4_r3_0_read_minimal as g4
import gs_registry
from gs_gate import GSGate
from lifemate import ASK, CatalogTool, model_name

gs_registry.load_modules("gates,g2_read_paging_drop,g4_r3_0_read_minimal")


def parse(argv):
    ap = argparse.ArgumentParser()
    gs_registry.add_flags(ap)
    return ap.parse_args(argv)


def P(**kw):
    return {"type": "string", **kw}


ENUM = P(enum=["wexo_a", "wexo_b"])
INT = {"type": "integer"}
BOOL = {"type": "boolean"}


TOOLS = [CatalogTool(name=model_name(s["name"]), spec=s, env=None) for s in SPECS]
CAT = SimpleNamespace(catalog={t.name: t for t in TOOLS})


def hook(*argv, text=NEUTRAL):
    cfg = gs_registry.build(parse([FLAG, *argv]))
    (h,) = cfg.make("gate", {"request_text": text})
    return h


def rw(h, name, args):
    out = h.rewrite(CAT, ToolCall(id="c", name=model_name(name), arguments=args))
    return None if out is None else out.arguments


class FakeEnv:
    def __init__(self):
        self.log = []

    def validate(self, name, args):
        return {"ok": True}

    def call(self, name, args):
        self.log.append((name, args))
        return {"ok": True, "done": True, "items": []}


def test_flag_off_parity():

    env = FakeEnv()
    cfg = gs_registry.build(parse([]))
    gate = GSGate(TOOLS, env, [], hooks=cfg.make("gate", {"request_text": NEUTRAL}))
    gate.get_response(ToolCall(id="c", name=model_name("zorp.scan"), arguments={"wexo": "wexo_a", "plinth": "p"}))
    assert env.log == [("zorp.scan", {"wexo": "wexo_a", "plinth": "p"})] and not gate.fires
