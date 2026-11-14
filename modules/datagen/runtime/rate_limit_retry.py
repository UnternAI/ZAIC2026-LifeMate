from __future__ import annotations

import asyncio
import random

RETRYABLE_STATUSES = frozenset({429, 503})


MAX_RETRIES = 5
_BACKOFF_CAP_SECONDS = 60.0
_sleep = asyncio.sleep


def is_retryable(status_code: int | None, delivery: str | None) -> bool:

    return delivery == "response_captured" and status_code in RETRYABLE_STATUSES


def backoff_seconds(status_code: int, retry: int, *, key_managed: bool) -> float:

    jitter = random.uniform(0, 0.5)
    if status_code == 429 and key_managed:
        return 0.5 + jitter
    return min(_BACKOFF_CAP_SECONDS, 2.0 ** (retry - 1)) + jitter


async def wait_before_retry(status_code: int, retry: int, *, key_managed: bool) -> None:
    await _sleep(backoff_seconds(status_code, retry, key_managed=key_managed))
