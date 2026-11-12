from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from dataclasses import field
from typing import Any
from typing import Mapping
from typing import Sequence

import numpy as np

from modules.datagen.runtime.configuration import Config
from modules.datagen.contracts.native import GateResult
import modules.datagen.checks.thinking.language as L
from modules.datagen.checks.episode import ASK
from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode import tool_map
from modules.datagen.checks.episode import trained_turns
from modules.datagen.checks.episode import unknown
import modules.datagen.checks.episode.provenance as prov
from modules.datagen.checks.episode.neardup import near_dup_rate
from modules.datagen.checks.episode.thinking import english_frame
from modules.datagen.checks.episode.textutil import QUOTED
from modules.datagen.checks.episode.textutil import sentences
from modules.datagen.checks.episode.textutil import vi_share
from modules.datagen.checks.episode.textutil import words

ENGLISH_P10_MIN = 0.7
OPENING_WORDS = 6
_ID_TOKEN = re.compile(
    r"(?<![\w.])[A-Za-z]+(?:[_-][A-Za-z0-9]+)*[_-]\d[A-Za-z0-9]*(?!\w)"
)


@dataclass(frozen=True)
class SessionStat:


    case_id: str
    source: str
    track: str
    behaviour: str
    reads_before_write: int | None
    n_calls: int
    apps: tuple[str, ...] = ()
    app_family: str | None = None
    multi_app: bool = False
    utterance: str | None = None
    opening: str | None = None
    closing: str | None = None
    english_shares: tuple[float, ...] = ()
    prov_quotas: tuple[str, ...] = ()
    cell_key: str | None = None

    frame_english_shares: tuple[float, ...] = ()


@dataclass(frozen=True)
class BatchView:
    cfg: Config
    blobs: Any
    sessions: Sequence[SessionStat]
    train_mix: Mapping[str, float]
    target_mix: Mapping[str, float] | None = (
        None
    )
    extras: Mapping[str, Any] = field(default_factory=dict)


def closing_key(note: str | None) -> str | None:

    sents = sentences(note or "")
    if not sents:
        return None
    s = QUOTED.sub("Q", sents[-1].casefold())
    s = _ID_TOKEN.sub("ID", s)
    s = re.sub(r"\d+", "#", s)
    return re.sub(r"[^\w#]+", " ", s).strip() or None


def opening_key(note: str | None) -> str | None:
    w = words((note or "").casefold())[:OPENING_WORDS]
    return " ".join(w) if w else None


def build_stat(
    *,
    case_id: str,
    source: str,
    track: str,
    behaviour: str,
    turns: Sequence[Any],
    terminal: str,
    kinds: Mapping[str, str],
    apps: Sequence[str] = (),
    app_family: str | None = None,
    multi_app: bool = False,
    utterance: str | None = None,
    prov_quotas: Sequence[str] = (),
    cell_key: str | None = None,
) -> SessionStat:


    def get(t: Any, key: str) -> Any:
        return t.get(key) if isinstance(t, dict) else getattr(t, key)

    reads, first_write, unknown_kind = 0, None, False
    for t in turns:
        call = get(t, "call")
        if not call or get(t, "result") is None or call.get("name") == ASK:
            continue
        kind = kinds.get(call["name"])
        if kind is None:
            unknown_kind = True
        elif kind == "write" and first_write is None:
            first_write = reads
        elif kind == "read" and first_write is None:
            reads += 1
    notes = [get(t, "note") for t in turns if get(t, "note")]
    stop = next(
        (get(t, "note") for t in reversed(turns) if get(t, "call") is None), None
    )
    return SessionStat(
        case_id=case_id,
        source=source,
        track=track,
        behaviour=behaviour,
        reads_before_write=None
        if (first_write is None or unknown_kind)
        else first_write,
        n_calls=sum(1 for t in turns if get(t, "result") is not None),
        apps=tuple(apps),
        app_family=app_family,
        multi_app=multi_app,
        utterance=utterance,
        opening=opening_key(notes[0]) if notes else None,
        closing=closing_key(stop) if terminal == "stop" else None,
        english_shares=tuple(1.0 - vi_share(n) for n in notes),
        prov_quotas=tuple(prov_quotas),
        cell_key=cell_key,
        frame_english_shares=note_english_shares(notes),
    )


def note_english_shares(notes: Sequence[str]) -> tuple[float, ...]:

    shares = (L.vietnamese_share(n) for n in notes)
    return tuple(1.0 - s for s in shares if s is not None)


def _app(tool: str | None) -> str | None:

    app = (tool or "").split(".", 1)[0]
    return app if app and app != ASK.split(".", 1)[0] else None


def case_apps(case: Any) -> tuple[str, ...]:

    names = [c.get("name") for c in case.gold.calls]
    if case.gold.ask_target:
        names.append(case.gold.ask_target[0])
    return tuple(sorted({a for n in names if (a := _app(n))}))


def train_behaviour_mix(ids: Sequence[str] | None = None) -> dict[str, float]:

    from common.env import load_samples
    from common.scoring import behaviour

    c = Counter(
        behaviour(s["label"]["tool_calls"])
        for s in load_samples("train")
        if ids is None or s["id"] in set(ids)
    )
    n = sum(c.values()) or 1
    return {k: c.get(k, 0) / n for k in THREE_CLASS}


def three_class(stats: Sequence[SessionStat]) -> dict[str, float]:
    c = Counter(
        "act" if s.behaviour in ("act", "read_only") else s.behaviour for s in stats
    )
    n = sum(c.values()) or 1
    return {k: c.get(k, 0) / n for k in THREE_CLASS}


def tvd(p: Mapping[str, float], q: Mapping[str, float]) -> float:
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in set(p) | set(q))


def _ctx(v: BatchView) -> GateCtx:
    return GateCtx(cfg=v.cfg.gates, blobs=v.blobs)


def _fin(
    v: BatchView,
    name: str,
    reasons: list[str],
    evidence: dict,
    checker: Any,
    criteria: dict,
) -> GateResult:
    return make_result(
        _ctx(v),
        name,
        "fail" if reasons else "pass",
        reasons,
        evidence,
        checker,
        criteria,
    )


def act_two_reads_gate(v: BatchView) -> GateResult:
    name = "ACT_2READ"
    acts = [
        s
        for s in v.sessions
        if s.source == "c2"
        and s.behaviour == "act"
        and s.reads_before_write is not None
    ]
    if not acts:
        return unknown(_ctx(v), name, "empty_applicable_set", act_two_reads_gate)
    share, lim = (
        sum(s.reads_before_write >= 2 for s in acts) / len(acts),
        v.cfg.gates.min_2read_frac_act_released,
    )
    return _fin(
        v,
        name,
        [] if share >= lim else [f"share_{share:.3f}_lt_{lim}"],
        {"share": share, "n_act": len(acts)},
        act_two_reads_gate,
        {"min_2read_frac_act_released": lim},
    )


def near_dup_rate_gate(v: BatchView) -> GateResult:
    name = "NEAR_DUP_RATE"
    texts = [s.utterance for s in v.sessions if s.source == "c2" and s.utterance]
    if len(texts) < 2:
        return unknown(_ctx(v), name, "empty_applicable_set", near_dup_rate_gate)
    rate, n = near_dup_rate(texts, v.cfg.gates.neardup_accepted)
    lim = v.cfg.gates.neardup_rate_max
    return _fin(
        v,
        name,
        [] if rate <= lim else [f"rate_{rate:.3f}_gt_{lim}"],
        {"rate": rate, "flagged": n, "n": len(texts)},
        near_dup_rate_gate,
        {"neardup_accepted": v.cfg.gates.neardup_accepted, "neardup_rate_max": lim},
    )


def _top_share(
    name: str, v: BatchView, keys: list[str], limit: float, checker: Any
) -> GateResult:
    if len(keys) < v.cfg.gates.closing_min_n:
        return unknown(
            _ctx(v),
            name,
            f"fewer_than_{v.cfg.gates.closing_min_n}",
            checker,
            {"n": len(keys)},
        )
    top, cnt = Counter(keys).most_common(1)[0]
    share = cnt / len(keys)
    return _fin(
        v,
        name,
        [] if share < limit else [f"top_share_{share:.3f}_ge_{limit}"],
        {"top": top, "share": share, "n": len(keys)},
        checker,
        {"limit": limit, "closing_min_n": v.cfg.gates.closing_min_n},
    )


def closing_top_gate(v: BatchView) -> GateResult:
    return _top_share(
        "CLOSING_TOP",
        v,
        [s.closing for s in v.sessions if s.closing],
        v.cfg.gates.closing_top_max,
        closing_top_gate,
    )


def opening_top_gate(v: BatchView) -> GateResult:
    return _top_share(
        "OPENING_TOP",
        v,
        [s.opening for s in v.sessions if s.opening],
        v.cfg.gates.opening_top_max,
        opening_top_gate,
    )


def english_p10_gate(v: BatchView) -> GateResult:
    name = "ENGLISH_P10"
    if english_frame(v.cfg.gates):
        return _english_frame_p10(v)
    shares = [x for s in v.sessions for x in s.english_shares]
    if not shares:
        return unknown(_ctx(v), name, "empty_applicable_set", english_p10_gate)
    p10 = float(np.percentile(shares, 10))
    return _fin(
        v,
        name,
        [] if p10 >= ENGLISH_P10_MIN else [f"p10_{p10:.3f}_lt_{ENGLISH_P10_MIN}"],
        {"p10": p10, "n_notes": len(shares)},
        english_p10_gate,
        {"english_p10_min": ENGLISH_P10_MIN},
    )


def _english_frame_p10(v: BatchView) -> GateResult:

    name = "ENGLISH_P10"
    shares = [x for s in v.sessions for x in s.frame_english_shares]
    if not shares:
        return unknown(_ctx(v), name, "empty_applicable_set", _english_frame_p10)
    floor = 1.0 - L.ENGLISH_MAX_VI_SHARE
    p10 = float(np.percentile(shares, 10))
    return _fin(
        v,
        name,
        [] if p10 > floor else [f"p10_{p10:.3f}_le_{floor}"],
        {"p10": p10, "n_notes": len(shares), "measure": "language.vietnamese_share"},
        _english_frame_p10,
        {"english_p10_gt": floor, "language_policy": v.cfg.gates.language_policy},
    )


def per_app_cap_gate(v: BatchView) -> GateResult:
    name, lim = "PER_APP_CAP", v.cfg.cases.c2.max_kept_per_app
    fam = Counter(s.app_family for s in v.sessions if s.source == "c2" and s.app_family)
    if not fam:
        return unknown(_ctx(v), name, "empty_applicable_set", per_app_cap_gate)
    over = {k: n for k, n in fam.items() if n > lim}
    return _fin(
        v,
        name,
        [f"over_cap:{k}" for k in sorted(over)],
        {"max_kept_per_app": lim, "over": over, "counts": dict(fam)},
        per_app_cap_gate,
        {"max_kept_per_app": lim},
    )


BATCH_GATES = (
    tvd_mix_gate,
    act_two_reads_gate,
    near_dup_rate_gate,
    closing_top_gate,
    opening_top_gate,
    english_p10_gate,
    per_app_cap_gate,
)


def evaluate_batch(view: BatchView) -> list[GateResult]:

    out = []
    for g in BATCH_GATES:
        try:
            out.append(g(view))
        except Exception as e:
            out.append(
                unknown(
                    _ctx(view),
                    g.__name__.removesuffix("_gate").upper(),
                    f"exception:{type(e).__name__}",
                    g,
                )
            )
    return out
