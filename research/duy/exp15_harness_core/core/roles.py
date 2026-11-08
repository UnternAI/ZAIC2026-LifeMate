from __future__ import annotations

import json
import os
import sys
from pathlib import Path

DUY = Path(__file__).resolve().parents[2]

EVENTS = os.environ.get("CORE_EVENTS")


def log(ep, role: str, **e) -> None:
    if EVENTS:
        with open(EVENTS, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": ep.item["id"], "round": ep.rounds, "role": role, **e}, ensure_ascii=False) + "\n")


def kind(agent, name: str) -> str:
    return (agent.catalog.get(name) or {}).get("kind", "")


class Role:
    name = "base"

    def state(self, ep) -> dict:
        return ep.__dict__.setdefault("_core", {}).setdefault(self.name, {})

    def tools(self, agent, ep) -> list[str]: return []
    def user_suffix(self, agent, ep) -> str: return ""
    def internal(self, agent, ep, name, args): return None
    def rewrite(self, agent, ep, name, args): return name, args
    def gate(self, agent, ep, name, args, key): return None
    def after(self, agent, ep, name, args, key, result): return result
    def annotate(self, agent, ep, name, result) -> str: return ""
    def messages(self, agent, ep, msgs, level): return msgs

    def block_once(self, ep, key: str) -> bool:

        seen = self.state(ep).setdefault("blocked", set())
        if key in seen:
            return False
        seen.add(key)
        return True


class G3(Role):
    name = "g3"

    def gate(self, agent, ep, name, args, key):
        from roles import g3_issue
        msg = g3_issue(name, args, agent.catalog.get(name, {}), self.state(ep).get("done", set()))
        if msg is None or not self.block_once(ep, key):
            return None
        log(ep, self.name, tool=name)
        return msg

    def after(self, agent, ep, name, args, key, result):
        from roles import call_key, ok
        if kind(agent, name) == "write" and ok(result):
            self.state(ep).setdefault("done", set()).add(call_key(name, args))
        return result


class R1(Role):
    name = "r1"

    def after(self, agent, ep, name, args, key, result):
        from roles import call_key, empty_lookup, r1_merge, retry_args
        if kind(agent, name) != "read" or not empty_lookup(result):
            return result
        rargs = retry_args(args, agent.catalog.get(name, {}))
        if rargs is None or call_key(name, rargs) == key:
            return result
        second = ep.env.call(name, rargs)
        ep.n_calls += 1
        log(ep, self.name, tool=name, args=args, retry=rargs, hit=not empty_lookup(second))
        return r1_merge(result, rargs, second)


class Checks(Role):
    name = "checks"

    def __init__(self, kinds=("weekday", "numcopy")):
        self.kinds = set(kinds)


MAX_CALC = 6


class Calc(Role):
    name = "calc"

    def __init__(self, hint: bool = False):
        self.hint = hint

    def tools(self, agent, ep):
        from calctool import CALC_SPEC, CALC_TOOL
        agent.catalog[CALC_TOOL] = CALC_SPEC
        return [CALC_TOOL]

    def user_suffix(self, agent, ep):
        if not self.hint:
            return ""
        from calctool import HINT
        return HINT


class G1(Role):
    name = "g1"

    def gate(self, agent, ep, name, args, key):
        if kind(agent, name) != "write" or not isinstance(args, dict):
            return None
        from gates import g1_issue, g1_message, seen_text_of
        last = max(i for i, m in enumerate(ep.messages) if m["role"] == "assistant")
        seen = (json.dumps([ep.item.get("context"), ep.item.get("history")], ensure_ascii=False) + "\n"
                + seen_text_of(ep.messages[:last] + ep.messages[last + 1:]))
        request = next((m["content"] for m in ep.messages if m["role"] == "user"), "")
        calc_results = ep.__dict__.get("_core", {}).get("calc", {}).get("results", [])
        issue = g1_issue(name, args, agent.catalog[name], seen, calc_results, request)
        if issue is None or not self.block_once(ep, key):
            return None
        log(ep, self.name, tool=name, arg=issue[0], value=issue[1])
        return g1_message(name, *issue)


class Exp06(Role):
    name = "exp06"


    def _h(self, agent, ep):
        st = self.state(ep)
        if "h" not in st:
            st["h"] = self.mod.EpisodeHooks(agent, ep)
        return st["h"]

    def rewrite(self, agent, ep, name, args):
        new = self._h(agent, ep).rewrite(name, args)
        if new != (name, args):
            log(ep, self.name, tool=name, new_tool=new[0], args=args, new=new[1])
        return new

    def after(self, agent, ep, name, args, key, result):
        self._h(agent, ep).observe(name, args, result)
        return result


class Ctx(Role):
    name = "ctx"

    def __init__(self, blocks: set[str]):
        import ctxmgr
        ctxmgr.BLOCKS.clear()
        ctxmgr.BLOCKS.update(b.upper() for b in blocks)
        self.mod = ctxmgr

    def messages(self, agent, ep, msgs, level):
        return self.mod.apply(agent, ep, msgs, level)
