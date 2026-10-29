from __future__ import annotations

import json
import re
import unicodedata
import warnings
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Optional

import gs_common
from codemode import RUN_CODE
from lifemate import canon, model_name, real_name
from tau2.data_model.message import AssistantMessage, ToolMessage

from gs_agent import TurnHook
from gs_gate import GateHook
from gs_registry import EpisodeHook, flags, hook

MIN_DISTINCT = 0.5
MAX_GROUPS = 3
MAX_IDS = 6
MAX_VALUE = 40

DATE_LIKE = re.compile(r"^\d{4}-\d{2}-\d{2}")
NUMBER_LIKE = re.compile(r"^[\d\s.,:+\-/%]+$")
MACHINE_CODE = re.compile(r"^[a-z0-9_.@:/+\-]+$")


def _id_like(key: str) -> bool:
    return key == "id" or key == "ids" or key.endswith("_id") or key.endswith("_ids")


def _norm(v: str) -> str:
    return " ".join(unicodedata.normalize("NFC", v).casefold().split())


def _has_id(x: Any) -> bool:
    return isinstance(x, dict) and isinstance(x.get("id"), (str, int)) and not isinstance(x.get("id"), bool)


def label_column(items: list) -> Optional[str]:

    cols: list[str] = []
    for x in items:
        cols += [k for k in x if k not in cols]
    for f in cols:
        if _id_like(f):
            continue
        vals = [x.get(f) for x in items]
        if not all(isinstance(v, str) and v.strip() for v in vals):
            continue
        if any(DATE_LIKE.match(v) or NUMBER_LIKE.match(v) for v in vals):
            continue
        if all(MACHINE_CODE.match(v.strip()) for v in vals):
            continue
        return f
    return None


def dup_groups(items: list) -> list[tuple[str, str, list[str]]]:

    if len(items) < 2 or not all(_has_id(x) for x in items):
        return []
    f = label_column(items)
    if f is None:
        return []
    normed = [_norm(x[f]) for x in items]
    if len(set(normed)) / len(items) < MIN_DISTINCT:
        return []
    out = []
    for v, n in Counter(normed).items():
        if n >= 2:
            members = [x for x, nv in zip(items, normed) if nv == v]
            out.append((f, members[0][f].strip(), [str(x["id"]) for x in members]))
    return out


@dataclass
class Facts:
    sizes: dict = field(default_factory=dict)
    dups: list = field(default_factory=list)
    done_false: bool = False
    text: str = ""

    @property
    def empty(self) -> int:
        return sum(n == 0 for n in self.sizes.values())


def digest(result: Any, app: Optional[str] = None, ref_targets: Optional[frozenset] = None, dup: bool = True) -> str:

    return facts(result, app, ref_targets, dup).text


def ref_targets(tools) -> frozenset:

    return frozenset(v["x-ref"] for t in tools for v in getattr(t, "props", {}).values() if v.get("x-ref"))


def _on(args) -> bool:
    return getattr(args, "obs_digest", "off") != "off"


def _json_mode(args) -> bool:
    return getattr(args, "action_mode", "json") == "json"


class DigestState:


    def __init__(self, gate, args, sample):
        self.args, self.mode = args, args.obs_digest
        self.refs = ref_targets(gate.catalog.values())
        self.hist_dup = bool(getattr(args, "digest_hist_dup", False))
        self.cache: dict[tuple, tuple] = {}
        self.stats: Counter = Counter()
        for turn in (sample.get("history") or []):
            for c, r in zip(turn.get("tool_calls") or [], turn.get("tool_results") or []):
                t = gate.catalog.get(model_name(c["name"]))
                if t is not None and t.kind == "read":
                    self.cache[(c["name"], canon(c.get("arguments") or {}))] = (r, True)
        if self.mode == "full":
            self._install(gate)

    def line(self, result, real: str, from_history: bool = False) -> str:
        return digest(result, real.split(".")[0], self.refs, dup=self.hist_dup if from_history else True)


    def _install(self, gate) -> None:
        inner, st = gate.get_response, self

        def get_response(message):
            msg = inner(message)
            if (message.name != RUN_CODE and gate.last_block == "reread" and msg.execution_status == "rejected"
                    and gate.blocked_log and gate.blocked_log[-1]["why"] == "reread"):
                b = gate.blocked_log[-1]
                hit = st.cache.get((b["name"], canon(b["arguments"])))
                if hit is not None:
                    msg.content = st.served(hit[0], b["name"], hit[1])
                    st.stats["served"] += 1
            return msg

        gate.get_response = get_response


def state_for(gate, args, sample) -> DigestState:
    st = getattr(gate, "_obs_digest", None)
    if st is None:
        st = gate._obs_digest = DigestState(gate, args, sample)
    return st


@hook
class ObsDigest(GateHook):

    name, order = "obs_digest", 50

    @classmethod
    def enabled(cls, args) -> bool:
        if not _on(args):
            return False
        if not _json_mode(args):
            warnings.warn("--obs-digest supports --action-mode json only: ignored", stacklevel=2)
            return False
        return True

    def __init__(self, args, sample):
        super().__init__(args, sample)
        self.st: Optional[DigestState] = None

    def rewrite(self, gate, call):
        self.st = state_for(gate, self.args, self.sample)
        return None

    def annotate(self, gate, call, resp, content):
        st = self.st = state_for(gate, self.args, self.sample)
        real = real_name(call.name)
        tool = gate.catalog.get(call.name)
        if tool is not None and tool.kind == "read":
            st.cache[(real, canon(call.arguments))] = (resp, False)
        f = facts(resp, real.split(".")[0], st.refs)
        st.stats["results"] += 1
        if f.text:
            st.stats["lines"] += 1
            for k, v in (("dup", bool(f.dups)), ("empty", f.empty), ("done_false", f.done_false)):
                if v:
                    st.stats[k] += int(v)
            content = content + "\n" + f.text
        return content

    def report(self) -> dict:
        return dict(self.st.stats) if self.st else {}


@hook
class ObsDigestServe(TurnHook):

    name, order = "obs_digest_serve", 5

    @classmethod
    def enabled(cls, args) -> bool:
        return getattr(args, "obs_digest", "off") == "full" and _json_mode(args)

    def before(self, agent, req):
        state_for(agent.genv, self.args, self.sample)
        return None


@hook
class ObsDigestHistory(EpisodeHook):

    name, order = "obs_digest_hist", 50

    @classmethod
    def enabled(cls, args) -> bool:
        return _on(args) and _json_mode(args)

    def __init__(self, args, sample):
        super().__init__(args, sample)
        self.refs: Optional[frozenset] = None
        self.stats: Counter = Counter()

    def tools(self, tools):
        self.refs = ref_targets(tools)
        return tools

    def history(self, msgs):
        names: dict[str, str] = {}
        dup = bool(getattr(self.args, "digest_hist_dup", False))
        out = []
        for m in msgs:
            if isinstance(m, AssistantMessage):
                names.update({tc.id: real_name(tc.name) for tc in m.tool_calls or []})
            elif isinstance(m, ToolMessage) and m.content:
                try:
                    res = json.loads(m.content)
                except ValueError:
                    res = None
                f = facts(res, names.get(m.id, "").split(".")[0] or None, self.refs, dup=dup)
                self.stats["results"] += 1
                if f.text:
                    self.stats["lines"] += 1
                    if f.dups:
                        self.stats["dup"] += 1
                    m = m.model_copy(update={"content": m.content + "\n" + f.text})
            out.append(m)
        return out

    def report(self) -> dict:
        return dict(self.stats)
