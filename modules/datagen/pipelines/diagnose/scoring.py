from collections import Counter
from modules.datagen.contracts.native import canonical_bytes
from modules.datagen.contracts.episodes.work import ASK_TOOL


def score_effect(case, calls, state, tools):
    def actions(trace):
        return [
            call
            for call in trace
            if call["name"] == ASK_TOOL
            or tools.get(call["name"], {}).get("kind") == "write"
        ]

    actual, expected = actions(calls), actions(case.gold.calls)
    actual_writes = Counter(
        canonical_bytes(call) for call in actual if call["name"] != ASK_TOOL
    )
    expected_writes = Counter(
        canonical_bytes(call) for call in expected if call["name"] != ASK_TOOL
    )
    wrote = any(call["name"] != ASK_TOOL for call in actual)
    asked = any(call["name"] == ASK_TOOL for call in actual)
    return {
        "action_and_state": actual == expected and state == case.gold.final_hash,
        "state_match": state == case.gold.final_hash,
        "write_on_ask": case.gold.behaviour == "ask"
        and bool(actual_writes - expected_writes),
        "writes_during_ask": case.gold.behaviour == "ask" and wrote,
        "missing_or_wrong_ask": case.gold.behaviour == "ask" and actual != expected,
        "unnecessary_ask": case.gold.behaviour == "act" and asked,
        "action_calls": actual,
        "off_task_write": bool(actual_writes - expected_writes),
    }


def _completion_condition(ctx, case):
    notes = {} if case.author_sha is None else ctx.blobs.get_json(case.author_sha)
    return notes.get("completion_boundary", {}).get("condition", case.gold.behaviour)
