from __future__ import annotations

import asyncio
from collections import Counter
import math
import time

from common.scoring import call_match, score_sample
from modules.agent.v75.toolcall import parse_output
from modules.datagen.checks.student import CompatibilityError, parse_action
from modules.datagen.contracts.core import canonical_hash
from modules.datagen.contracts.episodes.work import ASK_TOOL
from modules.datagen.runtime.native_completion import NativeStudentCompletionPort
from modules.datagen.runtime.student_capture import StudentCompletionPort
from modules.datagen.sft.student_check import judge

CONTEXT_LIMIT = 16384
SAMPLE_SECONDS = 30.0


def _seconds(seconds):
    if (
        type(seconds) not in (int, float)
        or not math.isfinite(seconds)
        or not 0 < seconds <= SAMPLE_SECONDS
    ):
        raise ValueError("diagnostic deadline must be finite and at most 30 seconds")
    return seconds


def _greedy(profile):
    if profile.parameters.temperature != 0 or profile.parameters.seed != 0:
        raise ValueError("diagnostic requires greedy decoding and seed zero")


async def run_selfthink_episode(port, agent, handle, *, started_at):

    if type(port) is not NativeStudentCompletionPort or agent.llm is not port.renderer:
        raise ValueError(
            "episode requires the same native completion and harness renderer owners"
        )
    if type(started_at) not in (int, float) or not math.isfinite(started_at):
        raise ValueError("sample start must be a finite monotonic timestamp")
    elapsed = time.monotonic() - started_at
    if not 0 <= elapsed < SAMPLE_SECONDS:
        raise ValueError(
            "sample deadline already exhausted or start lies in the future"
        )
    if (
        handle.ep.rounds
        or handle.ep.n_calls
        or handle.env.log
        or handle.env.get_tool_calls()
    ):
        raise ValueError("blind episode requires a fresh, unexecuted pipeline handle")
    steps = []
    peak = 0


    return await asyncio.wait_for(drive(), SAMPLE_SECONDS - elapsed)


def grade_step(item, output):

    calls, _ = parse_output(
        output.get("output", "").rsplit("</think>", 1)[-1], item["catalog"]
    )
    actual = [{"name": name, "arguments": args} for name, args in calls]
    expected = item["gold"]
    finish, delivery = output.get("finish"), output.get("delivery")
    if finish == "unsent" or delivery in {"reserved", "confirmed_not_sent"}:
        completion_status = "unsent"
    elif (
        finish not in {"stop", "length", "empty"}
        or output.get("response_complete") is False
        or delivery in {"dispatch_started", "delivery_unknown"}
    ):
        completion_status = "blocked_infra"
    else:
        completion_status = "complete" if finish == "stop" else "model_failure"
    evaluated = completion_status in {"complete", "model_failure"}
    complete = completion_status == "complete"


    complete &= output.get("response_complete", True)
    try:
        parse_action(
            output.get("output", "").rsplit("</think>", 1)[-1],
            [{"name": name, **spec} for name, spec in item["catalog"].items()],
        )
        parse_valid = True
    except CompatibilityError:
        parse_valid = False
    complete &= parse_valid
    return {
        "key": item["key"],
        "mode": output["mode"],
        "kind": item["kind"],
        "track": item["mode"],
        "calls": actual,
        "expected_calls": expected,
        "parse_valid": parse_valid,
        "completion_status": completion_status,
        "evaluated": evaluated,
        "delivery": delivery,
        "exact_calls_and_arguments": bool(
            complete and canonical_hash(actual) == canonical_hash(expected)
        )
        if evaluated
        else None,
        "scorer_compatible": bool(complete and judge(item, output))
        if evaluated
        else None,
        "expected_ask": any(c["name"] == ASK_TOOL for c in expected),
        "actual_ask": any(c["name"] == ASK_TOOL for c in actual),
        "expected_stop": not expected and item["kind"] == "stop",
        "actual_no_call": not actual,
        "scope": "supplied_prefix_step"
        if output["mode"] in PREFIX_ROLES
        else "selfthink_step",
        "full_blind_episode": False,
    }


def grade_episode(
    *,
    calls,
    state_hash,
    expected_calls,
    expected_state_hash,
    catalog,
    terminal,
    elapsed_seconds,
    peak_context_tokens,
    full_blind_episode,
):

    actual, expected = (
        Counter(map(canonical_hash, calls)),
        Counter(map(canonical_hash, expected_calls)),
    )
    extra = actual - expected
    actual_tools = Counter(c["name"] for c in calls)
    expected_tools = Counter(c["name"] for c in expected_calls)
    missing_tools = expected_tools - actual_tools
    surplus_tools = actual_tools - expected_tools
    unmatched_writes = sum(
        extra[identity]
        for identity, call in {canonical_hash(c): c for c in calls}.items()
        if catalog.get(call["name"], {}).get("kind") == "write"
    )
    surplus_writes = sum(
        count
        for name, count in surplus_tools.items()
        if catalog.get(name, {}).get("kind") == "write"
    )
    expected_ask = [c for c in expected_calls if c["name"] == ASK_TOOL]
    actual_ask = [c for c in calls if c["name"] == ASK_TOOL]
    state_match = state_hash == expected_state_hash
    within_budget = (
        0 <= elapsed_seconds <= SAMPLE_SECONDS
        and 0 <= peak_context_tokens <= CONTEXT_LIMIT
    )
    terminal_complete = terminal in {"stop", "no_call", "ask"}
    exact_calls = canonical_hash(calls) == canonical_hash(expected_calls)
    return {
        "scope": "full_blind_episode"
        if full_blind_episode
        else "conditioned_episode_diagnostic",
        "full_blind_episode": full_blind_episode,
        "calls": calls,
        "expected_calls": expected_calls,
        "state_match": state_match,
        "exact_calls_and_arguments": exact_calls,
        "common_score": score_sample(
            calls, state_hash, expected_calls, expected_state_hash, catalog
        )
        if within_budget
        else 0.0,
        "within_budget": within_budget,
        "elapsed_seconds": elapsed_seconds,
        "peak_context_tokens": peak_context_tokens,
        "terminal": terminal,
        "expected_ask": bool(expected_ask),
        "actual_ask": bool(actual_ask),
        "ask_correct": len(actual_ask) == len(expected_ask)
        and all(call_match(a, b, catalog) for a, b in zip(actual_ask, expected_ask)),
        "terminal_complete": terminal_complete,
        "premature_stop": terminal in {"stop", "no_call"}
        and bool(missing_tools or not state_match),
        "redundant_calls": sum(extra.values()),
        "extra_reads": sum(
            extra[canonical_hash(c)]
            for c in {canonical_hash(c): c for c in calls}.values()
            if catalog.get(c["name"], {}).get("kind") == "read"
        ),
        "extra_writes": unmatched_writes,
        "unmatched_write_calls": unmatched_writes,
        "surplus_write_calls": surplus_writes,
        "exact_trace_and_state": bool(
            within_budget and terminal_complete and state_match and exact_calls
        ),
        "action_and_state": bool(
            within_budget and terminal_complete and state_match and exact_calls
        ),
        "release_eligible": False,
    }


def compare_modes(rows, *, expected_keys):

    expected_keys = tuple(expected_keys)
    if len(set(expected_keys)) != len(expected_keys):
        raise ValueError("duplicate planned continuation key")
    pairs = {key: {} for key in expected_keys}
    for row in rows:
        if row["key"] not in pairs or row["mode"] not in MODES:
            raise ValueError("unplanned continuation receipt")
        pair = pairs[row["key"]]
        if row["mode"] in pair:
            raise ValueError("duplicate continuation receipt")
        pair[row["mode"]] = row
    summary = {
        mode: Counter(
            planned=len(pairs),
            receipts=0,
            evaluated=0,
            blocked_infra=0,
            unsent=0,
            exact=0,
            compatible=0,
        )
        for mode in MODES
    }
    complete = 0
    for pair in pairs.values():
        complete += set(pair) == set(MODES) and all(
            row.get("evaluated", False) for row in pair.values()
        )
        identities = {
            canonical_hash(
                {field: row[field] for field in ("expected_calls", "kind", "track")}
            )
            for row in pair.values()
        }
        if len(identities) > 1:
            raise ValueError("paired continuation reference or track changed")
        for mode, row in pair.items():
            summary[mode].update(
                receipts=1,
                evaluated=bool(row.get("evaluated", False)),
                blocked_infra=row.get("completion_status") == "blocked_infra",
                unsent=row.get("completion_status") == "unsent",
                exact=int(row["exact_calls_and_arguments"] is True),
                compatible=int(row["scorer_compatible"] is True),
            )
    return {
        "scope": "paired_step_continuation",
        "planned_units": len(pairs),
        "complete_three_mode_units": complete,
        "incomplete_units": len(pairs) - complete,
        "summary": {mode: dict(counts) for mode, counts in summary.items()},
        "pairs": pairs,
        "full_blind_episode": False,
        "release_eligible": False,
    }
