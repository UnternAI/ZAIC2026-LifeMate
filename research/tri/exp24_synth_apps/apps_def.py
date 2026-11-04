from __future__ import annotations

import random


def _t(name, kind, desc, props, required, returns):
    return {"name": name, "kind": kind, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}, "returns": returns, "app": name.split(".")[0]}
