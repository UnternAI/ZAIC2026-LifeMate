from __future__ import annotations

import json
import re
from collections import Counter
from collections import defaultdict
from pathlib import Path
from typing import Any
from typing import Iterable
from typing import Sequence

from modules.datagen.evaluation import repair_triage as triage

PAIR = "pair_partner_not_accepted"
MAX_REPAIRS = 2
SLOT_REF = re.compile(r"^(?P<family>[a-z][a-z0-9_]{2,40})\.(?P<slot>w[0-3]\.b(?:4[01]|3\d|[12]\d|\d))$")
RUN_VERSION = re.compile(r"_v(\d+)$")


NOTE_GATES = frozenset(
    {
        "THINK_LEN",
        "THINK_REGISTER",
        "THINK_META",
        "THINK_WIRE_NAME",
        "THINK_STYLE",
        "FREETEXT_WRITTEN",
        "TEMPORAL_DERIVATION",
        "CLOSING",
        "NO_GOLD_LEAK",
        "FUTURE_EVIDENCE",
    }
)
TURN_GATE_CODE = re.compile(r"turn_gate:([A-Z][A-Z0-9_]*)")
SCENARIO_DIFFS = frozenset({"id", "extra_arg", "extra_call"})


def _taxonomy():

    import scripts.datagen_failure_taxonomy as taxonomy

    return taxonomy


def _read_jsonl(path: Path) -> list[dict]:
    return triage.read_jsonl(path)


def run_version(run_name: str) -> int | None:

    m = RUN_VERSION.search(run_name)
    return int(m.group(1)) if m else None


def slot_ref(source_ref: str | None) -> tuple[str | None, str | None]:

    m = SLOT_REF.match(source_ref or "")
    return (m["family"], m["slot"]) if m else (None, None)


def note_failure(failures: Sequence[dict]) -> str | None:

    gates = [f for f in failures if f["gate"] != PAIR]
    if not gates:
        return None
    if all(_is_note(f["gate"]) for f in gates):
        return "note_only"
    for f in gates:
        m = TURN_GATE_CODE.search(f"{f['code']} {f['raw']}")
        if m and _is_note(m.group(1)):
            return "note_cutoff"
    return None


def _is_note(gate: str) -> bool:
    return gate in NOTE_GATES or gate.startswith("THINK_")


def _about_notes(failure: dict) -> bool:

    gate = failure["gate"]
    if _is_note(gate) or gate == "CALC":
        return True
    return gate == "PROVENANCE" and str(failure.get("code") or "").startswith("uncited_value")


def diff_kinds(
    gold_only: Sequence[dict], solver_only: Sequence[dict], catalog: dict
) -> list[str]:

    params = triage.param_index(catalog)
    by_name: dict[str, list[dict]] = defaultdict(list)
    for c in solver_only:
        by_name[c.get("name")].append(c)
    kinds: set[str] = set()
    for g in gold_only:
        match = by_name.get(g.get("name"))
        if not match:
            kinds.add("missing_call")
            continue
        ga, sa = g.get("arguments") or {}, match[0].get("arguments") or {}
        for arg in sorted(set(ga) | set(sa)):
            if ga.get(arg) == sa.get(arg):
                continue
            if arg not in ga:
                kinds.add("extra_arg")
            elif arg not in sa:
                kinds.add("missing_arg")
            else:
                kinds.add(_arg_kind(params.get((g["name"], arg)), arg))
    gold_names = {g.get("name") for g in gold_only}
    kinds.update("extra_call" for name in by_name if name not in gold_names)
    return sorted(kinds)


def _arg_kind(schema: dict | None, arg: str) -> str:
    if (schema and "x-ref" in schema) or arg == "id" or arg.endswith(("_id", "_ids")):
        return "id"
    if triage._free_text(schema):
        return "free_text"
    return "param"


def _case(run: Path, fields: dict, case_id: str | None) -> Any:

    from modules.datagen.sources.base import case_from_dict

    tax = _taxonomy()
    raw = tax.blob(run, (fields.get("case_blobs") or {}).get(case_id)) if case_id else None
    return case_from_dict(raw) if raw else None


def _queue(run: Path) -> dict[tuple, list[dict]]:

    out: dict[tuple, list[dict]] = defaultdict(list)
    for t in _read_jsonl(run / "sessions" / triage.QUEUE):
        changes = sorted(
            {c for i in t.get("issues") or () for c in i.get("allowed_changes") or ()}
        )
        out[(t["plan_id"], t.get("case_id"), t.get("track"))].append(
            {
                "route": t["route"],
                "owner": t["owner"],
                "stage": t["stage"],
                "causes": list(t.get("causes") or ()),
                "allowed_changes": changes,
            }
        )
    return out


def pair_only(row: dict) -> bool:

    return bool(row["failures"]) and all(f["gate"] == PAIR for f in row["failures"])


def latest(rows: Iterable[dict]) -> list[dict]:

    rows = list(rows)

    def order(r: dict) -> tuple:
        return (r.get("pack_version") or 0, str(r.get("run_created") or ""), str(r.get("run") or ""))

    top: dict[tuple, tuple] = {}
    for r in rows:
        if r.get("slot_key"):
            k = (r["family"], r["slot_key"])
            top[k] = max(top.get(k, order(r)), order(r))
    return [r for r in rows if not r.get("slot_key") or order(r) == top[(r["family"], r["slot_key"])]]


def _extend(target: Any, key: str | None, values: Iterable[Any]) -> None:

    items = target if key is None else target[key]
    for v in values:
        if v not in items:
            items.append(v)
    items.sort(key=str)


def _slots(rows: Iterable[dict]) -> dict[tuple, list[dict]]:
    out: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        out[(r["run"], r["plan_id"])].append(r)
    return out


def _track_status(rows: Sequence[dict], track: str) -> str | None:

    units = [r for r in rows if r["track"] == track]
    if not units:
        return None
    if all(r["disposition"] == "accepted" for r in units):
        return "accepted"
    if all(decided(r) for r in units):
        return "failed"
    return "pending"


def _rate(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def scoreboard(rows: Iterable[dict], packs: Sequence[Any]) -> list[dict]:

    tax = _taxonomy()
    flow_of = {
        (p.family.family_id, key): doc.flow
        for p in packs
        if p.family is not None
        for key, doc in p.flows.items()
    }
    authored = Counter(flow_of.values())
    per: dict[str, dict] = defaultdict(
        lambda: {
            "families": set(),
            "planned": 0,
            "text": Counter(),
            "asr": Counter(),
            "reasons": Counter(),
            "by_family": defaultdict(Counter),
        }
    )
    for unit_rows in _slots(latest(rows)).values():
        first = unit_rows[0]
        flow = (
            flow_of.get((first.get("family"), first.get("slot_key")))
            or next((r["flow"] for r in unit_rows if r.get("flow")), None)
            or "unknown"
        )
        p = per[flow]
        p["families"].add(first.get("family"))
        p["planned"] += 1
        for track in ("text", "asr"):
            status = _track_status(unit_rows, track)
            if status:
                p[track][status] += 1
        if (status := _track_status(unit_rows, "text")) in ("accepted", "failed"):
            p["by_family"][first.get("family")][status] += 1
        for r in unit_rows:
            if r["disposition"] == "rejected" and not pair_only(r):
                p["reasons"].update(
                    {tax._norm_code(f) for f in r["failures"] if f["gate"] != PAIR}
                )
    board = []
    for flow in sorted(set(per) | set(authored)):
        p = per[flow]
        halves = sum(
            1
            for c in p["by_family"].values()
            if c["failed"] and c["failed"] >= (c["failed"] + c["accepted"]) / 2
        )
        top = p["reasons"].most_common(1)
        dt = p["text"]["accepted"] + p["text"]["failed"]
        da = p["asr"]["accepted"] + p["asr"]["failed"]
        board.append(
            {
                "flow": flow,
                "families": len({f for f in p["families"] if f}),
                "slots_authored": authored.get(flow, 0),
                "slots_planned": p["planned"],
                "text_decided": dt,
                "accepted_text": p["text"]["accepted"],
                "text_rate": _rate(p["text"]["accepted"], dt),
                "asr_decided": da,
                "accepted_asr": p["asr"]["accepted"],
                "asr_rate": _rate(p["asr"]["accepted"], da),
                "top_reason": top[0][0] if top else None,
                "top_reason_count": top[0][1] if top else 0,
                "families_failing_half": halves,
                "hint": "review_flow" if halves >= 2 else None,
            }
        )
    return board


def _condition(name: str, n: int, d: int, threshold: float, trips: str) -> dict:
    value = _rate(n, d)
    tripped = value is not None and (value < threshold if trips == "below" else value > threshold)
    return {
        "name": name,
        "value": value,
        "count": n,
        "of": d,
        "threshold": threshold,
        "trips_when": trips,
        "tripped": tripped,
    }
