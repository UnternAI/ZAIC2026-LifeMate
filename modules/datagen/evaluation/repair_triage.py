from __future__ import annotations

import json
import re
from collections import Counter
from collections import defaultdict
from collections.abc import Iterable
from collections.abc import Mapping
from collections.abc import Sequence
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Literal

Route = Literal["repair_case", "reverify", "rescue", "adjudicate", "infra_retry", "diagnostic"]
Owner = Literal["author", "checker", "solver", "reviewer", "transport"]

SCHEMA = "repair_ticket.v1"


HARD_PHENOMENA = frozenset({"T8", "T18", "N1", "N3", "N4", "T20"})

CHECKER_LIMITS = {"CALC": frozenset({"temporal_unresolvable"})}
STATE_GATES = frozenset({"STATE_HASH", "WRITE_MATCH", "LB_SCORE", "NO_EXTRA_WRITE", "EXTRA_WRITE_ARGS"})
_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{1,2}:\d{2}.*)?$")
_TEMPORAL = frozenset({"date", "date-time", "time"})


@dataclass(frozen=True)
class Issue:


    criterion: str
    observed: str
    expected: str
    owner: Owner
    allowed_changes: tuple[str, ...]
    required_retests: tuple[str, ...]
    evidence: tuple[str, ...] = ()
    confidence: Literal["confirmed", "suspected"] = "confirmed"


@dataclass(frozen=True)
class RepairTicket:
    plan_id: str
    cell_key: str
    stage: Stage
    route: Route
    owner: Owner
    causes: tuple[str, ...]
    issues: tuple[Issue, ...] = ()
    case_id: str | None = None
    track: str | None = None
    attempts: tuple[str, ...] = ()
    hardness: dict[str, Any] = field(default_factory=dict)
    blind_safe: bool = True
    schema_version: str = SCHEMA

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, sort_keys=True)


def hardness(cell_key: str | None) -> dict[str, Any]:

    try:
        b, r, w, p, f, h, m, a, e = (cell_key or "").split(".")
        reads, writes, multi = int(r[1:]), int(w[1:]), m[1:] == "1"
    except ValueError:
        return {"behaviour": "unknown", "hard": False}
    prov = frozenset() if p[1:] == "-" else frozenset(p[1:].split("+"))
    phen = frozenset() if f[1:] == "-" else frozenset(f[1:].split("+"))
    return {
        "behaviour": b,
        "reads": reads,
        "writes": writes,
        "calc": "calc" in prov,
        "multi_app": multi,
        "history": h[1:],
        "phenomena": sorted(phen),
        "hard": reads >= 2 or multi or bool(phen & HARD_PHENOMENA),
    }


def _bucket(h: Mapping[str, Any]) -> dict[str, str]:
    return {
        "hard": "hard" if h.get("hard") else "easy",
        "reads": f"r{min(int(h.get('reads', 0)), 2)}{'+' if int(h.get('reads', 0)) >= 2 else ''}",
        "writes": f"w{min(int(h.get('writes', 0)), 2)}{'+' if int(h.get('writes', 0)) >= 2 else ''}",
        "calc": "calc" if h.get("calc") else "no_calc",
        "multi_app": "multi" if h.get("multi_app") else "single",
        "behaviour": str(h.get("behaviour")),
    }


def param_index(catalog: Mapping[str, Any]) -> dict[tuple[str, str], dict]:

    out: dict[tuple[str, str], dict] = {}
    for app in catalog.get("apps", ()):
        for tool in app.get("tools", ()):
            props = (tool.get("parameters") or {}).get("properties") or {}
            for name, schema in props.items():
                out[(tool["name"], name)] = schema
    return out


def _free_text(schema: Mapping[str, Any] | None) -> bool:
    if not schema or schema.get("type") != "string":
        return False
    return not schema.get("enum") and schema.get("format") not in _TEMPORAL and "x-ref" not in schema


def _write_calls(calls: Sequence[Mapping], params: Mapping[tuple[str, str], dict], kinds: Mapping[str, str]) -> list:
    return [c for c in calls if kinds.get(c["name"], "write") == "write"]


def _failures(gates: Iterable[Any]) -> dict[str, tuple[str, ...]]:
    out: dict[str, tuple[str, ...]] = {}
    for g in gates:
        name, status, codes = (
            (g.name, g.status, tuple(g.reason_codes))
            if hasattr(g, "name")
            else (g["name"], g["status"], tuple(g["reason_codes"]))
        )
        if status == "fail":
            out[name] = codes
    return out


def _base(code: str) -> str:
    return code.split("@")[0].split(":")[0]


def triage_solve(
    plan_id: str,
    cell_key: str,
    *,
    case_id: str,
    track: str,
    attempts: Sequence[str],
    last_gates: Iterable[Any],
    required_gates: Iterable[str] = STATE_GATES,
    gold_calls: Sequence[Mapping] = (),
    attempt_calls: Sequence[Mapping] = (),
    catalog: Mapping[str, Any] | None = None,
) -> RepairTicket:

    last_gates = tuple(last_gates)
    fails = _failures(last_gates)
    statuses: dict[str, list[str]] = defaultdict(list)
    for g in last_gates:
        name, status = (g.name, g.status) if hasattr(g, "name") else (g["name"], g["status"])
        statuses[name].append(status)
    params = param_index(catalog or {})
    kinds = {
        t["name"]: t.get("kind", "write")
        for app in (catalog or {}).get("apps", ())
        for t in app.get("tools", ())
    }
    common = dict(
        plan_id=plan_id,
        cell_key=cell_key,
        stage="solve",
        case_id=case_id,
        track=track,
        attempts=tuple(attempts),
        hardness=hardness(cell_key),
    )
    unknown = tuple(
        f"{name}:unknown" for name, values in sorted(statuses.items())
        if any(status not in {"pass", "fail"} for status in values)
    )
    if unknown or not last_gates:
        return RepairTicket(
            route="diagnostic", owner="checker", causes=unknown or ("missing_gate_evidence",), **common
        )
    if "CRITIC_AGREE" in fails:
        return RepairTicket(route="adjudicate", owner="reviewer", causes=("critic_disagrees",), **common)


    defects = gold_defects(gold_calls, attempt_calls, params, kinds) if fails.keys() & STATE_GATES else []
    if defects:
        return RepairTicket(
            route="repair_case",
            owner="author",
            causes=tuple(dict.fromkeys(d.criterion for d in defects)),
            issues=tuple(defects),
            **common,
        )
    limited = {
        name: codes
        for name, codes in fails.items()
        if name in CHECKER_LIMITS and {_base(c) for c in codes} <= CHECKER_LIMITS[name]
    }


    proofs = frozenset(required_gates) - limited.keys()
    state_ok = bool(proofs) and all(statuses.get(name) == ["pass"] for name in proofs)
    if limited and set(limited) == set(fails) and not state_ok:
        return RepairTicket(
            route="diagnostic",
            owner="checker",
            causes=tuple(f"{name}:missing" for name in sorted(proofs) if name not in statuses)
            or ("incomplete_state_evidence",),
            **common,
        )
    if state_ok and limited and set(limited) == set(fails):
        return RepairTicket(
            route="reverify",
            owner="checker",
            causes=tuple(f"{n}:{_base(c)}" for n, cs in limited.items() for c in cs),
            issues=(
                Issue(
                    criterion="checker_reads_derivation",
                    observed="applicable required checks pass; the derivation check could not parse the solver's bracket",
                    expected="checker resolves the same derivation; captured reasoning stays unchanged",
                    owner="checker",
                    allowed_changes=("checker",),
                    required_retests=("re-gate the captured attempt", "checker regression tests"),
                    evidence=tuple(f"{n}:{c}" for n, cs in limited.items() for c in cs),
                    confidence="suspected",
                ),
            ),
            **common,
        )
    return RepairTicket(
        route="rescue",
        owner="solver",
        causes=tuple(dict.fromkeys(f"{n}:{_base(c)}" for n, cs in fails.items() for c in cs)) or ("unsolved",),
        **common,
    )


def triage_verify(
    plan_id: str,
    cell_key: str,
    *,
    case_id: str,
    track: str,
    attempts: Sequence[str],
    reasons: Sequence[str],
) -> RepairTicket | None:

    codes = [r.split(":", 1)[1] if ":" in r else r for r in reasons]
    if codes and all("pair_partner_not_accepted" in c for c in codes):
        return None
    common = dict(
        plan_id=plan_id,
        cell_key=cell_key,
        stage="verify",
        case_id=case_id,
        track=track,
        attempts=tuple(attempts),
        hardness=hardness(cell_key),
        causes=tuple(dict.fromkeys(codes)) or ("verify",),
    )
    if any("CRITIC" in c for c in codes):
        return RepairTicket(route="adjudicate", owner="reviewer", **common)
    return RepairTicket(route="repair_case", owner="author", **common)


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text("utf-8").splitlines() if x.strip()]


def hard_share_gap(outcomes: Sequence[Mapping[str, Any]]) -> dict[str, float | int]:

    planned = list(outcomes)
    acc = [o for o in planned if o["disposition"] == "accepted"]

    def share(xs):
        return sum(bool((o.get("hardness") or hardness(o["cell_key"])).get("hard")) for o in xs) / len(xs) if xs else 0.0

    return {
        "planned": len(planned),
        "accepted": len(acc),
        "hard_share_planned": round(share(planned), 4),
        "hard_share_accepted": round(share(acc), 4),
        "gap": round(share(planned) - share(acc), 4),
    }


def summarize(run_root: Path) -> dict[str, Any]:
    sessions = Path(run_root) / "sessions"
    outcomes = read_jsonl(sessions / OUTCOMES)
    tickets = read_jsonl(sessions / QUEUE)
    return {
        "slots": len(outcomes),
        "dispositions": dict(Counter(o["disposition"] for o in outcomes)),
        "routes": dict(Counter(t["route"] for t in tickets)),
        "routes_hard": dict(Counter(t["route"] for t in tickets if t.get("hardness", {}).get("hard"))),
        "hard_share": hard_share_gap(outcomes),
        "yield_by_hardness": yield_by_hardness(outcomes),
    }
