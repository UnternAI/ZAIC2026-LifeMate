from __future__ import annotations
import json, os, sys, importlib
from pathlib import Path


def load_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def catalog(split):
    return json.load(open(DATA / split / f"{split}_tools_catalog.json", encoding="utf-8"))


def tools_by_name(split):
    return {t["name"]: t for a in catalog(split)["apps"] for t in a["tools"]}


def initial_state(split, sid):
    return json.load(open(DATA / split / f"{split}_environment" / sid / "state.json", encoding="utf-8"))


_ZT = {}


def zaic(split):

    if split in _ZT:
        return _ZT[split]
    for k in [k for k in sys.modules if k == "zaic_tools" or k.startswith("zaic_tools.")]:
        del sys.modules[k]
    sys.path.insert(0, str(DATA / split))
    mod = importlib.import_module("zaic_tools")
    sys.path.pop(0)
    _ZT.clear(); _ZT[split] = mod
    return mod
