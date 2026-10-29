from __future__ import annotations

import argparse
import importlib
import os
from dataclasses import dataclass, field
from typing import Callable


FLAGS: list[Callable[[argparse.ArgumentParser], None]] = []
HOOKS: list[type] = []
_loaded: list[str] = []


def flags(fn):

    FLAGS.append(fn)
    return fn


def hook(cls):

    if cls not in HOOKS:
        HOOKS.append(cls)
    return cls


class Hook:

    name = "hook"
    order = 100

    def __init__(self, args: argparse.Namespace, sample: dict):
        self.args, self.sample = args, sample

    @classmethod
    def enabled(cls, args: argparse.Namespace) -> bool:
        return False


class EpisodeHook(Hook):
    def tools(self, tools: list) -> list:
        return tools

    def instruction(self, text: str) -> str:
        return text

    def policy(self, text: str) -> str:
        return text

    def history(self, msgs: list) -> list:
        return msgs


def load_modules(extra: str | None = None) -> list[str]:
    names = GS_MODULES + [m for m in (extra or os.environ.get("GS_MODULES", "")).split(",") if m]
    for n in dict.fromkeys(names):
        if n not in _loaded:
            importlib.import_module(n)
            _loaded.append(n)
    return list(_loaded)


def add_flags(ap: argparse.ArgumentParser) -> None:
    for fn in FLAGS:
        fn(ap)


@dataclass
class GSConfig:

    args: argparse.Namespace
    gate: list[type] = field(default_factory=list)
    turn: list[type] = field(default_factory=list)
    episode: list[type] = field(default_factory=list)

    @property
    def names(self) -> list[str]:
        return [h.name for h in self.gate + self.turn + self.episode]

    def make(self, kind: str, sample: dict) -> list:
        return [cls(self.args, sample) for cls in getattr(self, kind)]


def build(args: argparse.Namespace) -> GSConfig:
    from gs_agent import TurnHook
    from gs_gate import GateHook
    on = sorted((h for h in HOOKS if h.enabled(args)), key=lambda h: h.order)
    return GSConfig(args=args, gate=[h for h in on if issubclass(h, GateHook)],
                    turn=[h for h in on if issubclass(h, TurnHook)],
                    episode=[h for h in on if issubclass(h, EpisodeHook)])


def off() -> GSConfig:

    return GSConfig(args=argparse.Namespace())
