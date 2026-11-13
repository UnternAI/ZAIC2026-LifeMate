import asyncio
from copy import deepcopy
from types import SimpleNamespace

from modules.datagen.checks.episode import GateCtx
from modules.datagen.checks.episode import make_result
from modules.datagen.checks.episode.episode import turn_tool_known
from modules.datagen.checks.episode.turn_support import support_issues
from modules.datagen.contracts.episodes.work import RoundCapture
from modules.datagen.graphs.native_episode import EpisodeIO
from modules.datagen.graphs.native_episode import build_episode_graph
from modules.datagen.runtime.episode.backends import Decision
from modules.datagen.runtime.storage.episode_store.blobs import HashOnlyBlobs


def issues(note, call=PAY, messages=MESSAGES):
    return support_issues(messages, TOOLS, note, call)


def test_a_derived_and_cited_step_passes():
    assert issues(GOOD) == []


def test_a_checker_error_is_unknown_not_a_failure():
    from modules.datagen.checks.episode import TurnCtx
    from modules.datagen.checks.episode.turn_support import turn_value_support

    broken = SimpleNamespace(round=0, prompt_sha1="a" * 40, messages=None)
    t = TurnCtx(gctx=GateCtx(SimpleNamespace(), HashOnlyBlobs()), capture=broken, tools=TOOLS)
    r = turn_value_support(t, SimpleNamespace(note="x", call=PAY))
    assert r.status == "unknown" and r.reason_codes[0].startswith("exception:")


CAPTURE = RoundCapture(round=0, prompt_sha1="a" * 40, messages=MESSAGES, tools=[])


class Scripted:
    turn_gated = True

    def __init__(self, keys):
        self.keys, self.resamples = iter(keys), []

    async def decide(self, capture, prior, *, resample):
        self.resamples.append(resample)
        return decision(next(self.keys))


def soft_gate(failing):
    def gate(t, d):
        bad = d.note in failing
        return make_result(t.gctx, "VALUE_SUPPORT", "fail" if bad else "pass", ["uncited:x"] if bad else [], {}, gate)

    return gate


def test_a_soft_failure_takes_the_next_blind_sample():
    backend, state, executed = run(["careless", "careful"], failing={"careless"})
    assert backend.resamples == [0, 1]
    assert executed == ["careful"]
    assert state["terminal"] == "stop"
    assert state["turns"][0].resample_reasons == ("VALUE_SUPPORT:uncited:x",)


def test_spent_resamples_execute_the_last_sample_instead_of_ending_the_attempt():
    backend, state, executed = run(["a", "b", "c"], failing={"a", "b", "c"})
    assert backend.resamples == [0, 1, 2]
    assert executed == ["c"]
    assert state["terminal"] == "stop"
    assert list(state["turns"][0].resample_reasons) == ["VALUE_SUPPORT:uncited:x"] * 3


def test_no_soft_gates_keep_the_stock_loop():
    backend, state, executed = run(["a"], failing=set())
    assert backend.resamples == [0] and executed == ["a"]
