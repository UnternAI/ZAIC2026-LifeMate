from __future__ import annotations


def _t(name, kind, desc, props, required, returns):
    return {"name": name, "kind": kind, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}, "returns": returns, "app": name.split(".")[0]}


def build(App, read, write):
    out = []
    for c in SLOT_APPS:
        out.append(_slot_app(App, read, write, c))
    for c in ORDER_APPS:
        out.append(_order_app(App, read, write, c))
    return out
