from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import runtime


class SimEnv:
    def __init__(self, rt, x):
        apps = {a: {"tools": v["tools"], "state": copy.deepcopy(x["_state"].get(a, {}))} for a, v in x["context"]["installed_apps"].items()}
        self.sim = rt["Simulator"]({"context": {"current_time": x["context"]["current_time"], "installed_apps": apps}}, rt["catalog"])
        self.calls, self.rt = [], rt

    def validate(self, name, args):
        return self.sim.validate(name, args)

    def call(self, name, args):
        self.calls.append({"name": name, "arguments": copy.deepcopy(args)})
        return self.sim.call(name, args)

    def get_tool_calls(self):
        return copy.deepcopy(self.calls)

    def get_state_hash(self):
        return self.rt["state_hash"](self.sim.states)


if __name__ == "__main__":
    main()
