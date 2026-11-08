from __future__ import annotations


def _t(name, kind, desc, props, required, returns):
    return {"name": name, "kind": kind, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}, "returns": returns, "app": name.split(".")[0]}


def build(App, read, write):
    return [_cart(App, read, write, c) for c in CART_APPS] + [_two(App, read, write, c) for c in TWO_APPS]
