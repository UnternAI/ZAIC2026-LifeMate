from __future__ import annotations

from copy import copy
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lmgen.harness.backends import Backend, TeacherBackend

RETRY_RESAMPLE_OFFSET = 1000
LOOKUP_RESAMPLE_OFFSET = 2000


def completion_backend(teacher, record, *, check_served_model):
    from .agent.agent_completion import COMPLETION_RETRY_REMINDER, specialize_completion
    from .graphs.completion import CompletionBackend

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
    from lmgen.schemas.work import ASK_TOOL

    from .agent.agent_lookup import LookupRetryBackend, LookupRetryUnavailable, lookup_retry_suffix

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


def build_thinking_backend(
    teacher: TeacherBackend, *, tools, completion: bool = True, lookup_retry: bool = False,
    record_completion=None, record_lookup=None, check_served_model,
) -> Backend:

    backend = teacher
    if completion:
        backend = completion_backend(teacher, record_completion, check_served_model=check_served_model)
    if lookup_retry:
        backend = lookup_backend(backend, teacher, tools, record_lookup, check_served_model=check_served_model)
    return backend
