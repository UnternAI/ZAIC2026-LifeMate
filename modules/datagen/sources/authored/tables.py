from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import replace
from typing import Any
from typing import ClassVar
from typing import Literal

from modules.datagen.sources.authored.flows import FLOWS
from modules.datagen.sources.authored.flows import session_shapes
from modules.datagen.sources.authored.pack import TOPUP_FIRST_INDEX
from modules.datagen.sources.authored.pack import WAVE_WORLDS
from modules.datagen.sources.authored.pack import WORLDS
from modules.datagen.sources.authored.pack import AuthoredPack
from modules.datagen.sources.authored.pack import PackIssue
from modules.datagen.sources.authored.pack import slot_key
from modules.datagen.sources.authored.pack import topup_names

History = Literal["none", "prior_task", "answer_question"]


@dataclass(frozen=True)
class SlotPlan:
    world: int
    index: int
    flow: str
    history: History
    reads: int = 0
    writes: int = 0
    phenomena: tuple[str, ...] = ()
    style: Literal["spoken", "written"] = "spoken"
    rules: tuple[str, ...] = ()


    alt_flows: ClassVar[tuple[str, ...]] = ()
    alt_history: ClassVar[tuple[str, ...]] = ()
    words: ClassVar[tuple[int, int] | None] = None

    @property
    def key(self) -> str:
        return slot_key(self.world, self.index)

    @property
    def wave(self) -> bool:

        return self.world in WAVE_WORLDS

    @property
    def topup(self) -> bool:

        return self.world in WORLDS and self.index >= TOPUP_FIRST_INDEX


@dataclass(frozen=True)
class TopupSlotPlan(SlotPlan):


    alt_flows: tuple[str, ...] = ()
    alt_history: tuple[str, ...] = ()
    words: tuple[int, int] | None = None


def _rows(world: int, rows: str, start: int = 0) -> tuple[SlotPlan, ...]:

    out = []
    for index, row in enumerate((r.split() for r in rows.split("|")), start):
        flow, reads, writes, history, *rest = row
        flow, *alt_flows = flow.split("/")
        history, *alt_history = history.split("/")
        words = next((tuple(int(n) for n in x[1:].split("-")) for x in rest if x.startswith("~")), None)
        style = "written" if "written" in rest else "spoken"
        rules = tuple(r for x in rest if x.startswith("!") for r in x[1:].split("+"))
        phen = tuple(p for x in rest if x != "written" and x[0] not in "!~" for p in x.split("+"))
        args = (world, index, flow, history, int(reads), int(writes), phen, style, rules)
        if world in WORLDS and index >= TOPUP_FIRST_INDEX:
            out.append(TopupSlotPlan(*args, tuple(alt_flows), tuple(alt_history), words))
        else:
            out.append(SlotPlan(*args))
    return tuple(out)


ALL_TABLES: dict[str, tuple[SlotPlan, ...]] = {**SLOT_TABLES, **WAVE_TABLES}


B3_FIRST_INDEX = 11

_B3_COMMON = "same_quantity+needed_reads+required_args+optional_args+one_reference+plausible"


TOPUP_DROP_ORDER["B3"] = tuple((B3_SCENARIOS[k],) for k in ("K6", "K4", "K3", "K2", "K5", "K1"))


B5_FIRST_INDEX = 20
_B5_COMMON = "chain3_edge+needed_reads+write_args+optional_args+allow_digits+one_reference+plausible"
_B5_LONG = f"chain3_apps+chain3_closing_text+{_B5_COMMON}"
_B5_ORDERS = f"chain3_apps+{_B5_COMMON}"


B6_ENGLISH_SHARE = 0.10


def tool_fits_kind(tool: str, kind: str) -> bool:

    return tool in B6_KIND_TOOLS.get(kind, (tool,)) and kind in B6_TOOL_KINDS.get(tool, (kind,))


B6_FIRST_INDEX = 25
_B6_COMMON = "t_create_only+t_alone+t_history_done+say_names+optional_args+one_reference+plausible"
_B6_READ = f"plain_read+needed_reads+same_quantity+{_B6_COMMON}"
_B6_ACROSS = f"chain3_across+chain3_closing_text+chain3_apps+chain3_edge+needed_reads+same_quantity+{_B6_COMMON}"
_B6_ORDERS = f"chain3_orders_lookup+chain3_apps+needed_reads+{_B6_COMMON}"


B7_FIRST_INDEX = 30
_B7_CHAIN = "goal_chain+needed_reads+required_args+optional_args+one_reference+plausible"
_B7_READ = "one_reference+plausible"
TOPUP_TABLES["B7"] = _rows(
    0,
    f"S4/G2 1 2 none/prior_task ~12-28 !{_B7_CHAIN}"
    f" | S4/G2 1 2 prior_task/none ~12-28 !{_B7_CHAIN}"
    f" | S5 1 0 none/prior_task ~8-20 !asks_not_orders+{_B7_READ}",
    B7_FIRST_INDEX,
) + _rows(
    1,
    f"S4/G2 1 2 prior_task/none ~12-28 !{_B7_CHAIN}"
    f" | S4/G2 1 2 none/prior_task ~12-28 !{_B7_CHAIN}"
    f" | S5 1 0 prior_task/none ~10-22 T6 !puts_off+{_B7_READ}",
    B7_FIRST_INDEX,
)


TOPUP_STACKS = frozenset({"B5", "B6", "B9"})


B8_FIRST_INDEX = 33


TOPUP_TABLES["B8"] = _rows(0, _B8_ROWS, B8_FIRST_INDEX) + _rows(1, _B8_ROWS, B8_FIRST_INDEX)


TOPUP_STACKS = frozenset({"B5", "B6", "B8", "B9"})


def flow_plan(plan: SlotPlan, flow: str | None) -> SlotPlan:

    if flow in FLOW_RULES and plan.topup and flow in (plan.flow, *plan.alt_flows):
        return replace(plan, rules=FLOW_RULES[flow])
    return plan


def _text_of(tool: Any) -> str:
    name = tool["name"] if isinstance(tool, dict) else tool.name
    desc = (tool.get("description") if isinstance(tool, dict) else tool.description) or ""
    return f"{' '.join(re.findall(r'[a-z0-9]+', name.lower()))} {desc}"


def t_overlap(specs: Iterable[Any], tool: str) -> list[str]:

    pattern = T_JOB.get(tool)
    out = []
    for spec in specs:
        app = spec["app_id"] if isinstance(spec, dict) else spec.app_id
        for t in spec["tools"] if isinstance(spec, dict) else spec.tools:
            kind = t["kind"] if isinstance(t, dict) else t.kind
            if pattern is not None and kind == "write" and pattern.search(_text_of(t)):
                out.append(f"{app}.{t['name'] if isinstance(t, dict) else t.name}")
    return out


def drop_order(topup: str) -> tuple[tuple[str, ...], ...]:

    if topup == "B7":
        return B7_DROP_ORDER
    return CHAIN3_DROP_ORDER if topup == "B5" else B6_DROP_ORDER if topup == "B6" else TOPUP_DROP_ORDER.get(topup, ())


def topup_plans(topup: str | None) -> tuple[SlotPlan, ...]:

    return tuple(s for name in topup_names(topup) for s in TOPUP_TABLES[name])


def topup_pairs(topup: str | None) -> dict[str, str]:

    return {d: a for name in topup_names(topup) for d, a in TOPUP_DERIVED_PAIRS.get(name, {}).items()}


def slot_plans(table: str, wave: str | None = None, topup: str | None = None) -> tuple[SlotPlan, ...]:

    return SLOT_TABLES[table] + (WAVE_TABLES[wave] if wave else ()) + topup_plans(topup)


def derived_pairs(wave: str | None = None, topup: str | None = None) -> dict[str, str]:

    return {**WAVE_DERIVED_PAIRS.get(wave or "", {}), **topup_pairs(topup)}


def summarize(tables: Sequence[str]) -> dict:

    rows = [r for t in tables for r in sessions(t)]
    n = len(rows)
    beh = Counter(r["behaviour"] for r in rows)
    called = [r for r in rows if r["behaviour"] != "empty"]
    multi = [r for r in called if r["multi_app"]]
    act = [r for r in rows if r["behaviour"] == "act"]
    asks = [r for r in rows if r["behaviour"] == "ask"]
    writes = Counter(r["writes"] for r in act)

    def share(k: int, d: int) -> float:
        return round(k / d, 4) if d else 0.0

    return {
        "sessions": n,
        "behaviour": dict(beh),
        "behaviour_share": {b: share(beh[b], n) for b in ("act", "read_only", "ask", "empty")},
        "multi_app": len(multi),
        "called": len(called),
        "multi_app_share": share(len(multi), len(called)),
        "three_app": sum(r["apps"] >= 3 for r in multi),
        "three_app_share_of_multi": share(sum(r["apps"] >= 3 for r in multi), len(multi)),
        "ask": {
            "ambiguous": sum(r["ask_kind"] == "ambiguous_ref" for r in asks),
            "after_write": sum(r["after_write"] for r in asks),
            "multi_app": sum(r["multi_app"] for r in asks),
        },
        "ask_share": {
            "ambiguous": share(sum(r["ask_kind"] == "ambiguous_ref" for r in asks), len(asks)),
            "after_write": share(sum(r["after_write"] for r in asks), len(asks)),
            "multi_app": share(sum(r["multi_app"] for r in asks), len(asks)),
        },
        "act_writes": {w: writes[w] for w in sorted(writes)},
        "act_writes_share": {w: share(writes[w], len(act)) for w in sorted(writes)},
        "act_2read": sum(r["reads"] >= 2 for r in act),
        "act_2read_share": share(sum(r["reads"] >= 2 for r in act), len(act)),
        "history": sum(r["history"] != "none" for r in rows),
        "history_share": share(sum(r["history"] != "none" for r in rows), n),
        "conditional": sum(r["conditional"] for r in rows),
        "conditional_share": share(sum(r["conditional"] for r in rows), n),
    }


def target_gaps(summary: dict) -> list[str]:

    out = []
    t = TARGETS["behaviour_share"]
    got = summary["behaviour_share"]
    tvd = 0.5 * sum(abs(got.get(k, 0.0) - v) for k, v in t["train"].items())
    if tvd > t["tvd_max"]:
        out.append(f"behaviour_share: TVD {tvd:.3f} > {t['tvd_max']}")
    for name in ("ask_share", "act_writes_share"):
        t, got = TARGETS[name], summary[name]
        for k, v in t["train"].items():
            if abs(got.get(k, 0.0) - v) > t["tol"]:
                out.append(f"{name}[{k}]: {got.get(k, 0.0)} vs train {v} (tol {t['tol']})")
    for name, t in TARGETS.items():
        if "low" in t and not t["low"] <= summary[name] <= t["high"]:
            out.append(f"{name}: {summary[name]} outside [{t['low']}, {t['high']}]")
    return out


def plan_for(table: str, key: str, wave: str | None = None, topup: str | None = None) -> SlotPlan | None:

    return next((s for s in slot_plans(table, wave, topup) if s.key == key), None)
