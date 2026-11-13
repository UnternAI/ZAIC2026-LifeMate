from dataclasses import replace
import json

import modules.datagen.checks.episode.registry as registry
from modules.datagen.contracts.native import GateResult, canonical_bytes, canonical_hash
from modules.datagen.contracts.episodes.work import CaseSpec, DEV_SYNTH
from modules.datagen.pipelines.native.ladder import (
    DEFERRED, SolveResult, gate_ctx, load_rollout, required_gates, run_ladder,
)
from modules.datagen.runtime.storage.episode_store.db import LedgerError
from modules.datagen.sources.base import load_case, put_case


def _snapshot(ctx, units):
    return [dict(
        case_sha=put_case(ctx.blobs, u.case), track=u.track,
        external={k: v.model_dump(mode="json") for k, v in u.external.items()},
        solve=json.loads(canonical_bytes(replace(u.solve, accepted=None))) if u.solve else None,
        rollout_sha=ctx.blobs.put(canonical_bytes(u.solve.accepted), "rollout").sha256
        if u.solve and u.solve.accepted else None,
        disposition=u.disposition, reject_kind=u.reject_kind, reasons=u.reasons,
        evaluation_scope=u.evaluation_scope,
    ) for u in units]


def _restore(ctx, values):
    from modules.datagen.pipelines.native.workflow import Unit

    units = []
    for v in values:
        s = v["solve"]
        solved = SolveResult(
            load_rollout(ctx.blobs, v["rollout_sha"]) if v["rollout_sha"] else None,
            tuple(s["attempts"]), tuple(tuple(GateResult.model_validate(g) for g in gs) for gs in s["gates"]),
            s["hard"], tuple(s["terminals"]), s["reject_kind"], tuple(s["reasons"]),
        ) if s else None
        units.append(Unit(
            load_case(ctx.blobs, v["case_sha"]), v["track"],
            {k: GateResult.model_validate(g) for k, g in v["external"].items()}, solved,
            disposition=v["disposition"], reject_kind=v["reject_kind"], reasons=v["reasons"],
            evaluation_scope=v["evaluation_scope"],
        ))
    return units


def _persist_cases(ctx, slot, cases):
    index = dict(ctx.ledger.slot_fields(slot.plan_id).get("case_blobs", {}))
    for case in cases:
        sha = put_case(ctx.blobs, case)
        if case.case_id in index and index[case.case_id] != sha:
            raise LedgerError("post-solve case identity changed")
        index[case.case_id] = sha
    ctx.ledger.set_slot(slot.plan_id, "solving", case_blobs=index)


def _eligible(flow, u, ticket):
    if DEV_SYNTH in u.case.tags or u.solve.infra_only:
        return False
    if ticket.route in ("rescue", "reverify"):
        return True
    return (ticket.route == "repair_case" and u.case.kind == "c2"
            and u.case.gold.behaviour == "act" and callable(getattr(flow.src, "repair_case", None))
            and bool(ticket.issues) and all("request_texts" in i.allowed_changes for i in ticket.issues))


def _held_labels(units, dropped, tickets, eligible):
    held = {u.label for u in units if u.label in tickets and u.label not in eligible}


    groups = {}
    for u in [*units, *dropped]:
        for key in ["case:" + u.case.case_id, *(t for t in u.case.tags if t.startswith("pair:"))]:
            groups.setdefault(key, set()).add(u.label)
    held.update(u.label for u in dropped)
    while True:
        expanded = held | set().union(*(g for g in groups.values() if g & held))
        if expanded == held:
            return held
        held = expanded
