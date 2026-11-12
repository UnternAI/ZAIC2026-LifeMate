from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from typing import Literal

import numpy as np

from modules.datagen.contracts.episodes.work import Behaviour

History = Literal["none", "prior_task", "answer_question", "self_correction"]


DEFAULT_NOT_FOUND_ASK_SHARE = 0.0


@dataclass(frozen=True)
class Cell:
    behaviour: Behaviour
    reads_before_write: int
    writes: int
    provenance: frozenset[str]
    phenomena: frozenset[str]
    history: History
    multi_app: bool
    ask_kind: Literal["missing_value", "ambiguous_ref", "not_found"] | None = None
    empty_kind: Literal["no_capability", "out_of_scope"] | None = None


    @classmethod
    def from_key(cls, key: str) -> Cell:

        b, r, w, p, f, h, m, a, e = key.split(".")

        def s(x: str) -> frozenset[str]:
            return frozenset() if x == "-" else frozenset(x.split("+"))

        return cls(
            behaviour=b,
            reads_before_write=int(r[1:]),
            writes=int(w[1:]),
            provenance=s(p[1:]),
            phenomena=s(f[1:]),
            history=h[1:],
            multi_app=m[1:] == "1",
            ask_kind=None if a[1:] == "-" else a[1:],
            empty_kind=None if e[1:] == "-" else e[1:],
        )


def largest_remainder(weights: dict[str, float], n: int) -> dict[str, int]:

    total = sum(weights.values())
    if n <= 0 or total <= 0:
        return {k: 0 for k in weights}
    raw = {k: n * w / total for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    rest = sorted(weights, key=lambda k: (-(raw[k] - out[k]), k))
    for k in rest[: n - sum(out.values())]:
        out[k] += 1
    return out


def _spread(rng: np.random.Generator, counts: dict[str, int]) -> list[str]:

    labels = [k for k, c in sorted(counts.items()) for _ in range(c)]
    return [labels[i] for i in rng.permutation(len(labels))]


def ask_kind_weights(c2: Any) -> dict[str, float]:

    kinds = dict(c2.ask_kinds)
    if "not_found" in kinds:
        return kinds
    scaled = {k: w * (1 - DEFAULT_NOT_FOUND_ASK_SHARE) for k, w in kinds.items()}
    return {**scaled, "not_found": DEFAULT_NOT_FOUND_ASK_SHARE}


def _behaviours(c2: Any) -> dict[str, float]:
    mix = dict(c2.mix)
    if c2.twins == "pair_ask":

        total = sum(ask_kind_weights(c2).values()) or 1.0
        twinned = 1 - ask_kind_weights(c2).get("not_found", 0.0) / total
        mix["act_write"] = max(0.0, mix["act_write"] - mix["ask"] * twinned)
    return mix


def _act_reads(rng: np.random.Generator, n: int, frac2: float) -> list[int]:
    n2 = round(frac2 * n)
    n3 = round(0.3 * n2)
    n0 = round((n - n2) / 3)
    out = [3] * n3 + [2] * (n2 - n3) + [0] * n0 + [1] * (n - n2 - n0)
    return [out[i] for i in rng.permutation(n)]


def _provenance(
    rng: np.random.Generator, cells: list[dict], quotas: dict[str, float]
) -> None:

    classes = _spread(rng, largest_remainder(quotas, len(cells)))
    reading = [i for i, c in enumerate(cells) if c["reads"] >= 1]
    for i, c in enumerate(cells):
        if c["reads"] == 0 and classes[i] == "result":
            j = next((j for j in reading if classes[j] != "result"), None)
            if j is not None:
                classes[i], classes[j] = classes[j], classes[i]
    for c, cls in zip(cells, classes):
        if cls == "result" and c["reads"] == 0:
            cls = "verbatim"
        kind = CLASS_KIND.get(cls) or ("free_text" if rng.random() < 0.5 else "enum")
        c["provenance"] = {kind} | ({"result"} if c["reads"] >= 1 else set())
        if cls in CLASS_PHENOMENON:
            c["phenomena"].add(CLASS_PHENOMENON[cls])


def _clear_ambiguous_ref_history(order: list[dict]) -> None:

    donors = (c for c in order if c["history"] == "none" and c["ask_kind"] != "ambiguous_ref")
    for c in order:
        if c["ask_kind"] == "ambiguous_ref" and c["history"] != "none":
            donor = next(donors, None)
            if donor is None:
                return
            c["history"], donor["history"] = "none", c["history"]


def quota_table(cfg: Any, total: int | None = None) -> dict[Cell, int]:

    c2 = cfg.cases.c2
    total = (
        c2.apps * c2.worlds_per_app * c2.blueprints_per_world
        if total is None
        else total
    )
    rng = np.random.default_rng(cfg.run.seed)
    beh = largest_remainder(_behaviours(c2), total)
    cells: list[dict] = []


    acts: list[int] = []
    for reads in _act_reads(rng, beh["act_write"], c2.min_2read_frac_act):
        acts.append(len(cells))
        add("act", reads, writes=1)
    _provenance(rng, [cells[i] for i in acts], c2.provenance)
    for _ in range(beh["read_only"]):
        add("read_only", int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15])))
    for kind in _spread(rng, largest_remainder(ask_kind_weights(c2), beh["ask"])):
        reads = (
            int(rng.choice([0, 1]))
            if kind == "missing_value"
            else int(rng.choice([1, 2], p=[0.7, 0.3]))
        )
        add("ask", reads, ask_kind=kind)
    for kind in _spread(rng, largest_remainder(c2.empty_kinds, beh["empty"])):
        add("empty", 0, empty_kind=kind)
    order = [cells[i] for i in rng.permutation(len(cells))]
    for c, h in zip(order, _spread(rng, largest_remainder(c2.history, len(order)))):
        c["history"] = h
    _clear_ambiguous_ref_history(order)
    multi = [c for c in order if c["behaviour"] in ("act", "read_only")]
    for c in multi[: round(c2.multi_app * total)]:
        c["multi_app"] = True
    for code, share in sorted(c2.phenomena.items()):
        ok = ELIGIBLE.get(code, lambda c: c["behaviour"] != "empty")
        pool = [c for c in order if ok(c) and code not in c["phenomena"]]
        have = sum(code in c["phenomena"] for c in order)
        for c in pool[: max(0, round(share * total) - have)]:
            c["phenomena"].add(code)
    for c in order:
        if c["behaviour"] == "act" and {"N1", "N2", "N3"} & c["phenomena"]:
            c["writes"] = 3 if "N1" in c["phenomena"] and rng.random() < 0.3 else 2
    table = Counter(
        Cell(
            behaviour=c["behaviour"],
            reads_before_write=c["reads"],
            writes=c["writes"],
            provenance=frozenset(c["provenance"]),
            phenomena=frozenset(c["phenomena"]),
            history=c["history"],
            multi_app=c["multi_app"],
            ask_kind=c["ask_kind"],
            empty_kind=c["empty_kind"],
        )
        for c in order
    )
    return dict(table)


def behaviour_counts(table: dict[Cell, int]) -> dict[str, int]:
    out: Counter = Counter()
    for cell, n in table.items():
        out[cell.behaviour] += n
    return dict(out)


def describe(cell: Cell, phenomena: Sequence[str] | None = None) -> dict:

    note = {"ask_kind_note": NOT_FOUND_NOTE} if cell.ask_kind == "not_found" else {}
    return {
        **note,
        "behaviour": cell.behaviour,
        "reads_before_write": cell.reads_before_write,
        "writes": cell.writes,
        "required_write_value_sources": sorted(cell.provenance),
        "phenomena": {
            p: PHENOMENA.get(p, p)
            for p in sorted(phenomena if phenomena is not None else cell.phenomena)
        },
        "history": cell.history,
        "multi_app": cell.multi_app,
        "ask_kind": cell.ask_kind,
        "empty_kind": cell.empty_kind,
    }
