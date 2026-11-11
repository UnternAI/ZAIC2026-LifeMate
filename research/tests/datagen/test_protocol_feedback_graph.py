import asyncio
from copy import copy
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode.episode import turn_tool_known
from modules.datagen.runtime.episode.backends import Decision
from modules.datagen.graphs.native_episode import EpisodeIO
from modules.datagen.graphs.native_episode import build_episode_graph
from modules.datagen.runtime.storage.episode_store.blobs import HashOnlyBlobs
from modules.datagen.contracts.episodes.work import RoundCapture

from modules.datagen.agents.protocol_feedback import ProtocolFeedbackBackend
from modules.datagen.agents.protocol_feedback import make_protocol_checker


class ScriptedTeacher:
    turn_gated = True


    async def decide(self, capture, prior, *, resample):
        self.requests.append(
            (deepcopy(capture.messages), deepcopy(capture.tools), self.suffix, resample)
        )
        return next(self.outputs)


def test_invalid_then_valid_uses_stock_resample_and_executes_only_fresh_valid_decision():
    good = decision(key="fresh-safe")
    teacher, state, executed, recorded, traces = run_stock(
        [decision(issues=("multi_call",)), good]
    )
    assert state["terminal"] == "stop"
    assert executed == ["fresh-safe"]
    assert len(recorded) == 1
    assert len(teacher.requests) == 2
    assert state["turns"][0].request_sha256 == good.request_sha256
    assert state["turns"][0].raw_message == good.raw_message
    assert state["turns"][0].resample_reasons == ("ONE_CALL:multi_call",)


def test_forbidden_meta_tool_is_recognized_by_canonical_checker_and_stock_gate():
    teacher, state, executed, recorded, traces = run_stock(
        [decision(name="speech.verify", key=str(i)) for i in range(3)]
    )
    assert state["terminal"] == "turn_gate:TOOL_KNOWN:meta_tool_call"
    assert executed == recorded == []
    assert len(teacher.requests) == 3
    assert "meta_tool_call" in teacher.requests[1][2]
    assert all(
        any(c.criterion == "TOOL_KNOWN" and c.status == "fail" for c in trace.checks)
        for trace in traces
    )


def test_stock_resamples_retain_prior_failure_and_pass_reminders_across_different_defects():
    teacher, state, executed, recorded, traces = run_stock(
        [
            decision(issues=("multi_call",), key="multi"),
            decision(issues=("bad_arguments",), key="malformed"),
            decision(key="valid-final"),
        ]
    )
    assert state["terminal"] == "stop"
    assert executed == ["valid-final"]
    assert len(teacher.requests) == 3
    assert state["turns"][0].resample_reasons == (
        "ONE_CALL:multi_call",
        "JSON_ARGS:bad_arguments",
    )
    last_suffix = teacher.requests[2][2]
    assert "ONE_CALL" in last_suffix and "multi_call" in last_suffix
    assert "JSON_ARGS" in last_suffix and "bad_arguments" in last_suffix
    assert "TOOL_KNOWN" in last_suffix
    assert len(recorded) == 1
