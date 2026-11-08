from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

import gs_common
from gs_common import OUTPUTS

from common.env import load_catalog, load_samples
from tau2.data_model.message import ToolCall

import eval_gs
import gs_registry
from block_analysis import TARGET, canon, kind_of, resolve, rows_of, saved_files
from gs_gate import GSGate
from lifemate import catalog_tools


class ReplayEnv:


    def __init__(self, results: list):
        self.results, self.k, self.log = list(results), 0, []

    def validate(self, name, args):
        return {"ok": True}

    def call(self, name, args):
        self.log.append((name, args))
        out = self.results[self.k] if self.k < len(self.results) else {"ok": False, "error": "replay exhausted"}
        self.k += 1
        return out


def build_args(report: dict, mode: str) -> object:
    gs_registry.load_modules(",".join(["block_reply", *(report.get("gs_modules") or [])]))
    ap = eval_gs.base_parser()
    gs_registry.add_flags(ap)
    args = ap.parse_args([])
    for k, v in (report.get("gs_flags") or {}).items():
        setattr(args, k, v)
    args.block_reply = mode
    return args


def replay(sample, catalog, calls, args, results):
    cfg = gs_registry.build(args)
    env = ReplayEnv(results)
    gate = GSGate(catalog_tools(sample, catalog, env), env, sample.get("history") or [], hooks=cfg.make("gate", sample))
    outs = []
    for cid, name, a, _ in calls:
        m = gate.get_response(ToolCall(id=cid, name=name, arguments=a))
        outs.append((m, gate.last_block))
    return gate, outs


if __name__ == "__main__":
    main()
