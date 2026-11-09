from __future__ import annotations

import copy
import json
import random
import re

META_APP = "sys"


def _syn(name: str, table: dict, taken: set) -> str:
    out = "_".join(table.get(t, t) for t in name.split("_"))
    if out == name:
        out = "my_" + name
    base, k = out, 2
    while out in taken:
        out, k = f"{base}_{k}", k + 1
    taken.add(out)
    return out


class Perturber:


    def text(self, s: str, tool: str | None = None) -> str:
        s = self._tool_re.sub(lambda m: self.tool[m.group(1)], s)
        if tool and self.mode == "synargs":
            for k, v in self.args.get(tool, {}).items():
                if k != v and "_" in k:
                    s = re.sub(rf"\b{re.escape(k)}\b", v, s)
        return s


    def call_fwd(self, name: str, args: dict) -> tuple[str, dict]:

        if name == "sys.ask_missing_info":
            t = args.get("tool_name")
            ps = args.get("params")
            return name, {**args, "tool_name": self.tool.get(t, t),
                          "params": [self.args.get(t, {}).get(p, p) for p in ps] if isinstance(ps, list) else ps}
        if name not in self.tool:
            return name, args
        m = self.args[name]
        return self.tool[name], {m.get(k, k): v for k, v in (args or {}).items()}

    def item(self, item: dict) -> dict:
        x = copy.deepcopy(item)
        ia = x["context"]["installed_apps"]
        x["context"]["installed_apps"] = {self.app.get(k, k): {**v, "tools": [self.tool.get(t, t) for t in v["tools"]]}
                                          for k, v in ia.items()}
        for h in x.get("history", []):
            if h.get("tool_calls"):
                h["tool_calls"] = [{**c, **dict(zip(("name", "arguments"), self.call_fwd(c["name"], c.get("arguments") or {})))}
                                   for c in h["tool_calls"]]
        x.pop("label", None)
        return x


class PerturbedEnv:


    def __init__(self, env, pert: Perturber, stats: dict):
        self._env, self._p, self._stats = env, pert, stats

    def _back(self, name: str, args: dict):
        if name == "sys.ask_missing_info":
            args = args if isinstance(args, dict) else {}
            t = self._p.inv_tool.get(args.get("tool_name"), args.get("tool_name"))
            ps = args.get("params")
            inv = self._p.inv_args.get(t, {})
            return name, {**args, "tool_name": t, "params": [inv.get(p, p) for p in ps] if isinstance(ps, list) else ps}
        if name in self._p.inv_tool:
            orig = self._p.inv_tool[name]
            inv = self._p.inv_args[orig]
            return orig, {inv.get(k, k): v for k, v in (args or {}).items()}
        return None, None


    def validate(self, name, args):
        orig, oargs = self._back(name, args)
        if orig is None:
            return self._reject(name)
        v = self._env.validate(orig, oargs)
        if not v.get("ok") and v.get("error"):
            v = {**v, "error": self._p.text(str(v["error"]), orig)}
        return v

    def call(self, name, args):
        orig, oargs = self._back(name, args)
        if orig is None:
            return self._reject(name)
        self._stats["calls"] = self._stats.get("calls", 0) + 1
        return self._env.call(orig, oargs)

    def __getattr__(self, k):
        return getattr(self._env, k)


if __name__ == "__main__":
    import sys
    cat = json.load(open(sys.argv[1], encoding="utf-8"))
    for m in ("syn", "sym", "synargs"):
        print(json.dumps(selfcheck(cat, m), ensure_ascii=False))
