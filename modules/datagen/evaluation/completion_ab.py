from collections import Counter

from modules.datagen.contracts.native import canonical_bytes
from modules.datagen.contracts.episodes.work import ASK_TOOL

from modules.datagen.runtime.thinking import LOOKUP_RESAMPLE_OFFSET
from modules.datagen.runtime.thinking import RETRY_RESAMPLE_OFFSET
from modules.datagen.runtime.thinking import completion_backend
from modules.datagen.runtime.thinking import lookup_backend


CONTROL = "specialized_blind"
TREATMENT = "completion_blind"
ARMS = (CONTROL, TREATMENT)
LOOKUP_TREATMENT = "completion_lookup"
LOOKUP_ARMS = (TREATMENT, LOOKUP_TREATMENT)
LOOKUP_TUNED_TREATMENT = "completion_lookup_tuned"
LOOKUP_TUNED_ARMS = (TREATMENT, LOOKUP_TUNED_TREATMENT)
LOOKUP_GROUNDED_TREATMENT = "completion_lookup_grounded"
LOOKUP_GROUNDED_ARMS = (LOOKUP_TREATMENT, LOOKUP_GROUNDED_TREATMENT)
EFFICIENT_TREATMENT = "completion_efficient"
EFFICIENT_ARMS = (LOOKUP_GROUNDED_TREATMENT, EFFICIENT_TREATMENT)
FOLDED_TREATMENT = "completion_folded"
EXPERT_TREATMENT = "completion_expert"
INSIGHT_ARMS = (EFFICIENT_TREATMENT, FOLDED_TREATMENT, EXPERT_TREATMENT)
PROTOCOL_TREATMENT = "completion_expert_protocol"
PROTOCOL_ARMS = (EXPERT_TREATMENT, PROTOCOL_TREATMENT)
PROFILE_PROTOCOL = "completion_profile_protocol"
PROFILE_INDEPENDENT_WORK = "completion_profile_independent_work"
PROFILE_COMPOSED = "completion_profile_composed"
PROFILE_TREATMENTS = (PROFILE_PROTOCOL, PROFILE_INDEPENDENT_WORK, PROFILE_COMPOSED)
LOOKUP_TREATMENTS = (
    LOOKUP_TREATMENT,
    LOOKUP_TUNED_TREATMENT,
    LOOKUP_GROUNDED_TREATMENT,
    EFFICIENT_TREATMENT,
    FOLDED_TREATMENT,
    EXPERT_TREATMENT,
    PROTOCOL_TREATMENT,
    *PROFILE_TREATMENTS,
)
COMPLETION_ARMS = (TREATMENT, *LOOKUP_TREATMENTS)
ERRORS = (
    "premature_stop",
    "extra_reads",
    "extra_writes",
    "unnecessary_ask",
    "missing_or_wrong_ask",
    "write_on_ask",
    "closing_failure",
)


def completion_metrics(case, calls, tools, terminal, *, state_match=True):


    def reads(trace):
        return sum(tools.get(call["name"], {}).get("kind") == "read" for call in trace)

    def writes(trace):
        return Counter(
            canonical_bytes(call)
            for call in trace
            if tools.get(call["name"], {}).get("kind") == "write"
        )

    expected_reads, actual_reads = reads(case.gold.calls), reads(calls)
    expected_writes, actual_writes = writes(case.gold.calls), writes(calls)
    missing_work = bool(expected_writes - actual_writes) or not state_match
    if not expected_writes:
        missing_work |= actual_reads < expected_reads
    return {
        "premature_stop": (
            terminal in ("stop", "no_call")
            and case.gold.behaviour in ("act", "read_only")
            and missing_work
        ),
        "extra_reads": max(0, actual_reads - expected_reads),
        "extra_writes": sum((actual_writes - expected_writes).values()),
        "unnecessary_ask": (
            case.gold.behaviour != "ask"
            and any(call["name"] == ASK_TOOL for call in calls)
        ),
    }


def compare_completion(slots, *, arms=ARMS, expected_units=None):

    lookup_comparison = all(arm in LOOKUP_TREATMENTS for arm in arms) or arms in (
        LOOKUP_ARMS,
        LOOKUP_TUNED_ARMS,
    )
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
            observed = {
                **row["result"],
                "closing_failure": any(
                    gate.startswith("CLOSING:")
                    and gate != "CLOSING:empty_applicable_set"
                    for gate in row["gate_failures"]
                ),
            }
            values[arm] = {error: observed[error] for error in ERRORS}
            summary[arm].update(values[arm])
            summary[arm].update(
                units=1,
                action_and_state=row["result"]["action_and_state"],
                all_gates_pass=row["all_gates_pass"],
            )
            if lookup_comparison:
                summary[arm]["lookup_events"] += len(row.get("lookup", ()))
        changes.append(
            {
                "group": group,
                "condition": before["condition"],
                "case_id": case_id,
                "track": track,
                **values,
            }
        )
    return {
        "paired_units": len(changes),
        "planned_units": (
            expected_units
            if expected_units is not None
            else sum(slot.get("planned_units", 0) for slot in slots)
        ),
        "summary": {arm: dict(counts) for arm, counts in summary.items()},
        "pairs": changes,
    }


def compare_insights(slots, *, expected_units):
    comparisons = {}
    for treatment in (FOLDED_TREATMENT, EXPERT_TREATMENT):
        arms = (EFFICIENT_TREATMENT, treatment)
        selected = [
            {**slot, "rows": [row for row in slot["rows"] if row["arm"] in arms]}
            for slot in slots
        ]
        comparisons[treatment] = compare_completion(
            selected, arms=arms, expected_units=expected_units
        )
    return comparisons
