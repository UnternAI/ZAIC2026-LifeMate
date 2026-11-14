from __future__ import annotations

from langgraph.graph import StateGraph, START, END
from pydantic import ValidationError

from modules.datagen.authored_flow.ledger import InfraError
from modules.datagen.contracts.authored_flow import (
    SlotState, SlotVersion, SlotDraftGen, CheckResult, Disposition, digest, gates_pass,
)


def build_authored_slot_graph(ports, *, repair_rounds=2, ledger=None):
    if not 0 <= repair_rounds <= 2:
        raise ValueError("check repair cap is 0..2")

    def wrap(stage, fn):
        async def node(state: SlotState):
            key = state.job.op_key(stage, len(state.trace))
            cached = ledger.get(key) if ledger else None
            if cached is not None:
                return SlotState.model_validate(cached).model_dump()
            try:
                result = await fn(state)
            except InfraError as exc:
                result = state.model_copy(update={"disposition": Disposition.blocked_infra, "reason": str(exc)})
            result = result.model_copy(update={"trace": [*state.trace, stage]})
            if ledger:
                ledger.put(key, stage, result.model_dump(mode="json"))
            return result.model_dump()
        return node

    async def generate(s, mode):
        raw, messages = await ports.generate(s, mode)
        try:
            draft = SlotDraftGen.model_validate(raw).root
            if "skip" in draft:
                return s.model_copy(update={"messages": messages, "disposition": Disposition.dropped, "reason": draft["skip"]})
            slot = s.job.slot
            if f"flows/{slot}.json" not in draft:
                raise ValueError("answer names another slot")
        except (ValueError, ValidationError):
            return s.model_copy(update={"messages": messages, "draft": None, "check": CheckResult(rc=1, issues=[{"where": s.job.slot, "code": "answer_format", "message": "answer must contain the matching flow and scenario objects"}])})
        await ports.write(s.job.slot, draft)
        origin = "author" if mode == "write" else {"check": "repair_check", "gates": "repair_gates", "review": "repair_review"}[mode]
        version = SlotVersion(job=s.job, n=len(s.versions), origin=origin,
                              flow_sha=digest(draft[f"flows/{slot}.json"]), scenario_sha=digest(draft[f"scenarios/{slot}.json"]))
        return s.model_copy(update={"draft": draft, "messages": messages, "versions": [*s.versions, version], "check": None, "gates": []})

    async def write(s):
        if s.disposition:
            return s
        return await generate(s, "write")

    async def check(s):
        if s.disposition or s.draft is None:
            return s
        return s.model_copy(update={"check": await ports.check(s.job.slot)})

    async def habit(s):
        return s.model_copy(update={"gates": await ports.habit(s)})

    async def review(s):
        return s.model_copy(update={"reviews": [*s.reviews, *await ports.review(s)]})

    async def repair(s):
        if s.check and s.check.issues:
            mode = "check"
        elif not gates_pass({"habit_gate"}, s.gates):
            mode = "gates"
        else:
            mode = "review"
        used = dict(s.repairs_used)
        used[mode] += 1
        return await generate(s.model_copy(update={"repairs_used": used, "pending": mode}), mode)

    async def select(s):
        if s.disposition:
            return s
        current = [r for r in s.reviews if r.round == s.repairs_used["review"]]
        approved = bool(current) and all(r.verdict.verdict == "pass" for r in current) and s.check is not None and not s.check.issues and gates_pass({"habit_gate"}, s.gates)
        return s.model_copy(update={"disposition": Disposition.approved if approved else Disposition.dropped,
                                    "reason": "all required gates and reviews passed" if approved else "bounded repairs exhausted"})

    def after_check(s):
        if s.disposition:
            return "select"
        if not s.check or s.check.issues:
            return "repair" if s.repairs_used["check"] < repair_rounds else "select"
        return "habit_gate"

    def after_habit(s):
        if s.disposition:
            return "select"
        if not gates_pass({"habit_gate"}, s.gates):
            return "repair" if s.repairs_used["gates"] < 1 else "select"
        return "review"

    def after_review(s):
        if s.disposition:
            return "select"
        current = [r for r in s.reviews if r.round == s.repairs_used["review"]]
        if current and all(r.verdict.verdict == "pass" for r in current):
            return "select"
        return "repair" if s.repairs_used["review"] < 1 else "select"

    g = StateGraph(SlotState)
    for stage, fn in {"write": write, "check": check, "habit_gate": habit, "review": review, "repair": repair, "select": select}.items():
        g.add_node(stage, wrap(stage, fn))
    g.add_edge(START, "write")
    g.add_edge("write", "check")
    g.add_conditional_edges("check", after_check, {n:n for n in ("select", "repair", "habit_gate")})
    g.add_conditional_edges("habit_gate", after_habit, {n:n for n in ("select", "repair", "review")})
    g.add_conditional_edges("review", after_review, {n:n for n in ("select", "repair")})
    g.add_edge("repair", "check")
    g.add_edge("select", END)
    return g.compile()
