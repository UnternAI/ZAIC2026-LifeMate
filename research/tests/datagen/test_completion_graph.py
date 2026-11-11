import asyncio
from dataclasses import dataclass
from dataclasses import replace
from types import SimpleNamespace

import pytest

import modules.datagen.graphs.completion as completion
from modules.datagen.contracts.completion import CompletionObligation
from modules.datagen.contracts.completion import CompletionReview


def fixture(proposals, reviews, retries=()):
    traces, dispatches = [], []
    proposals, reviews, retries = iter(proposals), iter(reviews), iter(retries)

    async def solve(prefix, prior, *, resample):
        dispatches.append(("solve", prefix.prompt_sha1, prior, resample))
        return next(proposals)


    async def retry(prefix, prior, *, resample):
        dispatches.append(("retry", prefix.prompt_sha1, prior, resample))
        return next(retries)

    backend = completion.CompletionBackend(
        SimpleNamespace(decide=solve, turn_gated=True),
        specialize,
        retry,
        scope_id="attempt",
        record=traces.append,
    )
    return backend, traces, dispatches


def test_first_turn_empty_abstains_and_unavailable_review_preserves_original():
    blind = Decision()
    backend, traces, calls = fixture(
        (blind, blind),
        (("abstain",), completion.CompletionUnavailable("malformed")),
    )

    async def run():
        return [
            await backend.decide(capture(0, tool=False), [], resample=i)
            for i in range(2)
        ]

    assert asyncio.run(run()) == [blind, blind]
    assert [call[0] for call in calls] == ["solve", "specialist", "solve", "specialist"]
    assert [trace.outcome for trace in traces] == ["abstained", "review_unavailable"]
