from __future__ import annotations

import json
import warnings
from collections import Counter
from typing import Any, Optional

import gs_common
from lifemate import ASK, canon, model_name, real_name
from tau2.data_model.message import ToolMessage

from gates import Timeline, RereadSubset, same_value
from gs_gate import GateHook
from gs_registry import flags, hook

REREAD_KINDS = ("reread", "reread_subset")
NEVER = ("bad_ask",)


def abstract_text(kind: str) -> str:
    return REASON.get(kind, REASON_OTHER)


def kind_of(why: str) -> str:
    return why.split(":")[0]


def error_flag(resp: Any) -> bool:

    return not (isinstance(resp, dict) and resp.get("ok", True))


@hook
class BlockReply(GateHook):
    name, order = "block_reply", 900


    def __init__(self, args, sample):
        super().__init__(args, sample)
        self.mode = args.block_reply
        spec = (getattr(args, "block_reply_kinds", "") or "").strip()
        self.all_kinds = spec == "all"
        self.kinds = set(REREAD_KINDS) if not spec else set(spec.split(",")) - {""}
        if self.mode == "substitute":
            self.kinds &= set(REREAD_KINDS)
        self.tl: Optional[Timeline] = None
        self.text: dict[int, tuple[str, bool]] = {}
        self.stats: Counter = Counter()
        self.replies: list[dict] = []


    def _tl(self, gate) -> Timeline:
        if self.tl is None:
            self.tl = Timeline(gate, [])
            for turn in self.sample.get("history") or []:
                for c, r in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
                    self.tl.add(c["name"], c.get("arguments") or {}, r, "history")
                    self.text[len(self.tl.evs) - 1] = (json.dumps(r, ensure_ascii=False), error_flag(r))
        return self.tl

    def annotate(self, gate, call, resp, content):
        tl = self._tl(gate)
        tl.add(call.name, call.arguments or {}, resp)
        self.text[len(tl.evs) - 1] = (content, error_flag(resp))
        return content

    def _earlier(self, gate, call, kind: str) -> Optional[tuple[str, bool]]:
        tl = self._tl(gate)
        args, real = call.arguments or {}, real_name(call.name)
        if kind == "reread":
            key = canon(args)
            for e in reversed(tl.evs):
                if e["kind"] == "read" and e["name"] == real and canon(e["args"]) == key:
                    return self.text.get(e["i"])
            return None
        for e in tl.fresh_reads():
            if e["name"] != real or e["args"] == args or set(e["args"]) & RereadSubset.PAGING:
                continue
            if all(k in args and same_value(args[k], v) for k, v in e["args"].items()):
                return self.text.get(e["i"])
        return None

    def _applies(self, kind: str) -> bool:
        if kind in NEVER:
            return False
        return True if self.all_kinds else kind in self.kinds


    def block_reply(self, gate, call, why, msg):
        kind = kind_of(why)
        if not self._applies(kind):
            return None
        if self.mode == "substitute":
            hit = self._earlier(gate, call, kind)
            if hit is None:
                self.stats["fallback_echo"] += 1
                return None
            content, error = hit
            new = ToolMessage(id=msg.id, role="tool", content=content, requestor=msg.requestor, error=error)
            how = "substituted"
        else:
            content = abstract_text(kind) if self.mode == "abstract" else admissible_text(gate)
            new = msg.model_copy(update={"content": content})
            how = self.mode
        self.stats[f"reply_{kind}"] += 1
        self.replies.append({"kind": kind, "how": how})
        return new

    def report(self) -> dict:
        return {"mode": self.mode, "replies": self.replies, **{k: v for k, v in self.stats.items()}}
