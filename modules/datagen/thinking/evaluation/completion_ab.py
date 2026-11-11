from collections import Counter
from copy import copy
from functools import partial

from lmgen.contracts import canonical_bytes
from lmgen.schemas.work import ASK_TOOL


CONTROL = "specialized_blind"
TREATMENT = "completion_blind"
ARMS = (CONTROL, TREATMENT)
LOOKUP_TREATMENT = "completion_lookup"
LOOKUP_ARMS = (TREATMENT, LOOKUP_TREATMENT)
LOOKUP_TUNED_TREATMENT = "completion_lookup_tuned"
LOOKUP_TUNED_ARMS = (TREATMENT, LOOKUP_TUNED_TREATMENT)
LOOKUP_TREATMENTS = (LOOKUP_TREATMENT, LOOKUP_TUNED_TREATMENT)
COMPLETION_ARMS = (TREATMENT, *LOOKUP_TREATMENTS)
RETRY_RESAMPLE_OFFSET = 1000
LOOKUP_RESAMPLE_OFFSET = 2000
ERRORS = ("premature_stop", "extra_reads", "extra_writes", "unnecessary_ask",
          "missing_or_wrong_ask", "write_on_ask", "closing_failure")


def completion_backend(teacher, record, *, check_served_model):
    from ..agent.agent_completion import COMPLETION_RETRY_REMINDER, specialize_completion
    from ..graphs.completion import CompletionBackend

    retry_teacher = copy(teacher)
    retry_teacher.suffix = f"{teacher.suffix}\n\n{COMPLETION_RETRY_REMINDER}"

    async def checked_decision(backend, capture, prior, resample):
        decision = await backend.decide(capture, prior, resample=resample)
        check_served_model(backend.provider.profile.name, decision.served_model)
        return decision

    class CheckedSolver:
        turn_gated = teacher.turn_gated

        async def decide(self, capture, prior, *, resample):
            return await checked_decision(teacher, capture, prior, resample)

    async def retry(capture, prior, *, resample):
        return await checked_decision(retry_teacher, capture, prior, resample + RETRY_RESAMPLE_OFFSET)

    specialist = partial(specialize_completion, teacher=teacher, check_served_model=check_served_model)
    return CompletionBackend(CheckedSolver(), specialist, retry, scope_id=teacher.attempt_id, record=record)


def lookup_backend(backend, teacher, tools, record, *, check_served_model):
    from lmgen.providers.base import ProviderError

    from ..agent.agent_lookup import LookupRetryBackend, LookupRetryUnavailable, lookup_retry_suffix

    async def retry(capture, prior, candidate, *, resample):
        retry_teacher = copy(teacher)
        retry_teacher.suffix = lookup_retry_suffix(teacher.suffix, candidate)
        try:
            decision = await retry_teacher.decide(capture, prior, resample=resample + LOOKUP_RESAMPLE_OFFSET)
        except ProviderError as error:
            if error.kind == "retryable":
                raise LookupRetryUnavailable from error
            raise
        check_served_model(teacher.provider.profile.name, decision.served_model)
        return decision

    return LookupRetryBackend(backend, retry, tools=tools, ask_tool=ASK_TOOL, record=record)


def completion_metrics(case, calls, tools, terminal, *, state_match=True):

    def reads(trace):
        return sum(tools.get(call["name"], {}).get("kind") == "read" for call in trace)

    def writes(trace):
        return Counter(canonical_bytes(call) for call in trace
                       if tools.get(call["name"], {}).get("kind") == "write")

    expected_reads, actual_reads = reads(case.gold.calls), reads(calls)
    expected_writes, actual_writes = writes(case.gold.calls), writes(calls)
    missing_work = bool(expected_writes - actual_writes) or not state_match
    if not expected_writes:
        missing_work |= actual_reads < expected_reads
    return {
        "premature_stop": (terminal in ("stop", "no_call")
                           and case.gold.behaviour in ("act", "read_only") and missing_work),
        "extra_reads": max(0, actual_reads - expected_reads),
        "extra_writes": sum((actual_writes - expected_writes).values()),
        "unnecessary_ask": (case.gold.behaviour != "ask"
                            and any(call["name"] == ASK_TOOL for call in calls)),
    }


def compare_completion(slots, *, arms=ARMS, expected_units=None):

    lookup_comparison = arms in (LOOKUP_ARMS, LOOKUP_TUNED_ARMS)
    pairs = {}
    for slot in slots:
        for row in slot["rows"]:
            key = (slot["group"], row["case_id"], row["track"])
            pair = pairs.setdefault(key, {})
            if row["arm"] in pair:
                raise ValueError(f"duplicate completion A/B receipt: {key}")
            pair[row["arm"]] = row
    summary = {arm: Counter(dict.fromkeys(ERRORS, 0)) for arm in arms}
    changes = []
    for (group, case_id, track), pair in sorted(pairs.items()):
        if set(pair) != set(arms) or any(row["blocked_infra"] for row in pair.values()):
            continue
        before, after = (pair[arm] for arm in arms)
        for field in ("case_sha256", "first_student_prompt"):
            if before[field] != after[field]:
                raise ValueError(f"completion A/B changed {field}: {case_id}.{track}")
        values = {}
        for arm, row in pair.items():
            observed = {**row["result"], "closing_failure": any(
                gate.startswith("CLOSING:") and gate != "CLOSING:empty_applicable_set"
                for gate in row["gate_failures"]
            )}
            values[arm] = {error: observed[error] for error in ERRORS}
            summary[arm].update(values[arm])
            summary[arm].update(units=1, action_and_state=row["result"]["action_and_state"],
                                all_gates_pass=row["all_gates_pass"])
            if lookup_comparison:
                summary[arm]["lookup_events"] += len(row.get("lookup", ()))
        changes.append({"group": group, "condition": before["condition"], "case_id": case_id,
                        "track": track, **values})
    return {
        "paired_units": len(changes),
        "planned_units": (expected_units if expected_units is not None
                          else sum(slot.get("planned_units", 0) for slot in slots)),
        "summary": {arm: dict(counts) for arm, counts in summary.items()},
        "pairs": changes,
    }
