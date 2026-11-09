import asyncio
from datetime import datetime, timezone
from decimal import Decimal

import pytest

from lmgen.providers.base import Pricing, TokenUsage
from lmgen.providers.pricing import is_peak, reserve_usd, settle_usd
from lmgen.providers.ratelimit import CircuitBreaker, RateController, backoff


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    async def sleep(self, d):
        self.t += d


def test_rpm_window_waits_for_the_oldest_stamp():
    c = Clock()
    rc = RateController(10, 10, 2, clock=c, sleep=c.sleep)

    async def go():
        for _ in range(3):
            async with rc.slot():
                pass

    asyncio.run(go())
    assert c.t == pytest.approx(60)


def test_slot_enforces_the_concurrency_limit():
    rc = RateController(1, 1, None)
    log = []

    async def worker(i):
        async with rc.slot():
            log.append(("in", i))
            await asyncio.sleep(0)
            log.append(("out", i))

    async def go():
        await asyncio.gather(worker(0), worker(1))

    asyncio.run(go())
    assert log == [("in", 0), ("out", 0), ("in", 1), ("out", 1)]


def test_circuit_breaker_needs_count_and_rate():
    b = CircuitBreaker(min_errors=8, max_rate=0.5, window=50)
    for _ in range(40):
        b.record(True)
    for _ in range(8):
        b.record(False)
    assert not b.is_open
    b2 = CircuitBreaker()
    for _ in range(7):
        b2.record(False)
    assert not b2.is_open
    b2.record(False)
    assert b2.is_open
    b2.record(True)
    assert b2.is_open


def test_backoff_doubles_to_30_and_honours_retry_after():
    slept = []

    async def sleep(d):
        slept.append(d)

    async def go():
        await backoff(1, None, sleep=sleep)
        await backoff(10, None, sleep=sleep)
        await backoff(1, 99, sleep=sleep)

    asyncio.run(go())
    assert 2 <= slept[0] < 3 and 30 <= slept[1] < 31 and slept[2] == 99


def test_is_peak_weekdays_only_and_end_exclusive():
    assert is_peak(datetime(2026, 11, 9, 2, 0, tzinfo=timezone.utc), WINDOWS)
    assert not is_peak(datetime(2026, 11, 9, 4, 0, tzinfo=timezone.utc), WINDOWS)
    assert is_peak(datetime(2026, 11, 9, 9, 59), WINDOWS)
    assert not is_peak(datetime(2026, 11, 8, 2, 0, tzinfo=timezone.utc), WINDOWS)
