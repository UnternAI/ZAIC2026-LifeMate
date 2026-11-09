from __future__ import annotations

import json


def register(zt) -> list[dict]:

    from zaic_tools.apps.base import App, read, write
    out = []
    for cls, spec in build(App, read, write):
        zt.APPS.setdefault(cls.name, cls)
        for t in spec["tools"]:
            zt.TOOLS[t["name"]] = t["kind"]
        out.append(spec)
    return out


def specs_only() -> list[dict]:
    from zaic_tools.apps.base import App, read, write
    return [s for _, s in build(App, read, write)]


def check_names(*catalog_paths) -> None:

    mine = set()
    for s in specs_only():
        mine |= {s["id"]} | {t["name"] for t in s["tools"]}
    for p in catalog_paths:
        cat = json.load(open(p, encoding="utf-8"))
        names = {a["id"] for a in cat["apps"]} | {t["name"] for a in cat["apps"] for t in a["tools"]}
        clash = mine & names
        assert not clash, f"name clash with {p}: {sorted(clash)}"
