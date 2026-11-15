from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from typing import Any
from typing import Literal

from modules.datagen.sources.authored import known
from modules.datagen.sources.authored.pack import FlowDoc
from modules.datagen.sources.authored.pack import PackIssue

RoleClass = Literal["M", "P", "H", "?", "T"]
Kind = Literal["read", "write"]
Step = tuple[RoleClass, Kind]


T = "T"


@dataclass(frozen=True)
class Flow:
    id: str
    behaviour: Literal["act", "read_only", "ask", "empty"]
    steps: tuple[Step, ...] = ()
    optional: tuple[int, ...] = ()
    ask_role: RoleClass | None = None
    ask_kind: Literal["missing_value", "ambiguous_ref", "not_found"] | None = None
    empty_kind: Literal["no_capability", "out_of_scope"] | None = None
    twin: bool = False
    note: str = ""


    table: str = ""

    @property
    def apps(self) -> int:

        roles = {r for r, _ in self.steps if r != "?"}
        if self.ask_role:
            roles.add(self.ask_role)
        return len(roles)

    @property
    def multi_app(self) -> bool:
        return self.apps >= 2

    @property
    def calls_t(self) -> bool:

        return any(role == T for role, _ in self.steps)

    @property
    def shape(self) -> str:

        parts = []
        for i, (role, kind) in enumerate(self.steps):
            s = f"{kind[0]}{role}"
            parts.append(f"({s})" if i in self.optional else s)
        if self.ask_role:
            parts.append(f"ask({self.ask_role})")
        return " ".join(parts) or "(no call)"


def _f(fid: str, behaviour: str, shape: str = "", **kw) -> Flow:

    steps, optional = [], []
    for tok in shape.split():
        if tok.startswith("("):
            optional.append(len(steps))
        tok = tok.strip("()")
        steps.append((tok[1], "read" if tok[0] == "r" else "write"))
    return Flow(fid, behaviour, tuple(steps), tuple(optional), **kw)


_ASK = dict(ask_role="M", twin=True)

B3_FLOWS = B3_FREE_FLOWS + ("K1p", "K1x", "K2p", "K2x", "K3m", "K3p", "K4h", "K4p", "K5p", "K6p", "K6h", "K6x")
CHAIN3_FLOWS = ("F4", "F4c", "T3", "T3r", "T3q", "C5", "C5f", "R4", "R4c") + CHAIN3_ORDER_FLOWS
GOAL_FLOWS = ("G2",)


def uses_t(doc: Any) -> bool:

    flow = FLOWS.get(getattr(doc, "flow", None) or "")
    return bool(flow and flow.calls_t)


def kinds_for(doc: Any, tool_kinds: dict[str, str]) -> dict[str, str]:

    return {**tool_kinds, **known.kinds()} if uses_t(doc) else tool_kinds


def act_steps(flow: Flow) -> tuple[tuple[Step, ...], tuple[int, ...]]:

    if flow.twin and flow.ask_role:
        return flow.steps + ((flow.ask_role, "write"),), flow.optional
    return flow.steps, flow.optional


def realise(flow: Flow, calls: list[tuple[str, Kind]]) -> dict[str, str] | None:

    steps, optional = act_steps(flow)
    if any(role in FREE for role, _ in steps):
        return _realise_free(steps, optional, calls)

    def go(i: int, j: int, p: str | None) -> dict[str, str] | None:
        if i == len(steps):
            return ({"P": p} if p else {}) if j == len(calls) else None
        if i in optional:
            got = go(i + 1, j, p)
            if got is not None:
                return got
        if j == len(calls):
            return None
        role_class, kind = steps[i]
        role, ckind = calls[j]
        if role_class == T or role == T:
            return go(i + 1, j + 1, p) if (role_class, role, ckind) == (T, T, kind) else None
        if ckind != kind or role not in ROLE_CLASS:
            return None
        cls = ROLE_CLASS[role]
        if cls not in _ANY.get(role_class, (role_class,)):
            return None
        if cls == "P":
            if p is not None and p != role:
                return None
            return go(i + 1, j + 1, role)
        return go(i + 1, j + 1, p)

    return go(0, 0, None)


def _realise_free(steps: tuple[Step, ...], optional: tuple[int, ...], calls: list[tuple[str, Kind]]) -> dict[str, str] | None:


    def go(i: int, j: int, bound: dict[str, str]) -> dict[str, str] | None:
        if i == len(steps):
            return bound if j == len(calls) else None
        if i in optional:
            got = go(i + 1, j, bound)
            if got is not None:
                return got
        if j == len(calls):
            return None
        letter, kind = steps[i]
        role, ckind = calls[j]
        if letter == T or role == T:
            return go(i + 1, j + 1, bound) if (letter, role, ckind) == (T, T, kind) else None
        if ckind != kind or role not in ROLE_CLASS:
            return None
        if letter in bound:
            return go(i + 1, j + 1, bound) if bound[letter] == role else None
        return None if role in bound.values() else go(i + 1, j + 1, {**bound, letter: role})

    return go(0, 0, {})


def _realisations(flow: Flow) -> set[tuple[Kind, ...]]:

    steps, optional = act_steps(flow)
    out = set()
    for k in range(len(optional) + 1):
        for present in combinations(optional, k):
            out.add(tuple(kind for i, (_, kind) in enumerate(steps) if i not in optional or i in present))
    return out


def role_realisations(flow: Flow) -> set[tuple[Step, ...]]:

    steps, optional = act_steps(flow)
    out: set[tuple[Step, ...]] = set()
    for k in range(len(optional) + 1):
        for present in combinations(optional, k):
            seqs: list[tuple[Step, ...]] = [()]
            for i, (role, kind) in enumerate(steps):
                if i in optional and i not in present:
                    continue
                seqs = [s + ((r, kind),) for s in seqs for r in _ANY.get(role, (role,))]
            out.update(seqs)
    return out


def collisions(ids: tuple[str, ...] | None = None) -> set[tuple[str, str]]:

    out = set()
    for a in ids or tuple(FLOWS):
        fa = FLOWS[a]
        for b, fb in FLOWS.items():
            if a == b or (fa.twin, fa.behaviour) != (fb.twin, fb.behaviour) or not fa.steps or fa.table != fb.table:
                continue
            if role_realisations(fa) & role_realisations(fb):
                out.add(tuple(sorted((a, b))))
    return out


def same_calls(ids: tuple[str, ...]) -> set[tuple[str, str]]:

    out = set()
    for a in ids:
        fa = FLOWS[a]
        for b, fb in FLOWS.items():
            if fa.table != fb.table and (fa.twin, fa.behaviour) == (fb.twin, fb.behaviour) and fa.steps and role_realisations(fa) & role_realisations(fb):
                out.add((a, b))
    return out


def expected_kinds(flow: Flow, n_calls: int) -> tuple[Kind, ...] | None:

    seqs = {s for s in _realisations(flow) if len(s) == n_calls}
    return seqs.pop() if len(seqs) == 1 else None


def session(flow: Flow, kinds: tuple[Kind, ...]) -> tuple[int, int]:

    if flow.behaviour == "empty":
        return 0, 0
    if flow.twin:
        kinds = kinds[:-1]
    writes = sum(k == "write" for k in kinds)
    first = next((i for i, k in enumerate(kinds) if k == "write"), None)
    if first is not None:
        return first, writes
    return sum(k == "read" for k in kinds), writes


def session_shapes(flow: Flow) -> set[tuple[int, int]]:

    return {session(flow, kinds) for kinds in _realisations(flow)}


def _app(tool: str) -> str:
    return tool.split(".", 1)[0]


def cell_issues(
    flow: Flow,
    doc: FlowDoc,
    *,
    tool_kinds: dict[str, str] | None = None,
    slot: str | None = None,
) -> list[PackIssue]:

    path = _path(slot)
    out: list[PackIssue] = []
    cell, bp = doc.cell, doc.blueprint

    def bad(code: str, msg: str) -> None:
        out.append(PackIssue(path=path, code=code, message=f"{flow.id}: {msg}"))

    if cell.behaviour != flow.behaviour:
        bad("cell_behaviour", f"behaviour {cell.behaviour}, flow is {flow.behaviour}")
    if doc.twin != flow.twin:
        bad("cell_twin", f"twin must be {flow.twin}")
    if cell.ask_kind != flow.ask_kind:
        bad("cell_ask_kind", f"ask_kind {cell.ask_kind}, flow wants {flow.ask_kind}")
    if cell.empty_kind != flow.empty_kind:
        bad("cell_empty_kind", f"empty_kind {cell.empty_kind}, flow wants {flow.empty_kind}")
    apps = {_app(c.tool) for c in bp.calls}
    if bp.ask is not None:
        apps.add(_app(bp.ask.tool))
    if cell.multi_app != (len(apps) >= 2):
        bad("cell_multi_app", f"multi_app {cell.multi_app}, the calls use {len(apps)} app(s)")
    if tool_kinds is not None and all(c.tool in tool_kinds for c in bp.calls):
        kinds = tuple(tool_kinds[c.tool] for c in bp.calls)
    else:
        kinds = expected_kinds(flow, len(bp.calls))
        if kinds is None:
            bad("cell_calls", f"{len(bp.calls)} call(s) cannot realise {flow.shape}")
            return out
    rbw, writes = session(flow, kinds)
    if cell.reads_before_write != rbw:
        bad("cell_reads", f"reads_before_write {cell.reads_before_write}, the session has {rbw}")
    if cell.writes != writes:
        bad("cell_writes", f"writes {cell.writes}, the session has {writes}")
    return out
