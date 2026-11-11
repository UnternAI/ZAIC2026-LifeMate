from __future__ import annotations

from copy import copy
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from lmgen.harness.backends import Backend, TeacherBackend

RETRY_RESAMPLE_OFFSET = 1000
LOOKUP_RESAMPLE_OFFSET = 2000


def completion_backend(teacher, record, *, check_served_model, efficient=False, expert_prompts=False):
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

    specialist = partial(specialize_completion, teacher=teacher, check_served_model=check_served_model,
                         **({"format_repair": True} if efficient else {}),
                         **({"expert_prompts": True} if expert_prompts else {}))
    return CompletionBackend(CheckedSolver(), specialist, retry, scope_id=teacher.attempt_id, record=record)


def lookup_backend(backend, teacher, tools, record, *, check_served_model, grounding=True, review_read_probes=False,
                   review_folded_queries=False, expert_prompts=False):
    from lmgen.providers.base import ProviderError
    from lmgen.schemas.work import ASK_TOOL

    from .agent.agent_lookup import LookupRetryBackend, LookupRetryUnavailable, lookup_retry_suffix


    return LookupRetryBackend(backend, retry, tools=tools, ask_tool=ASK_TOOL, record=record, grounding=grounding,
                              review_read_probes=review_read_probes, review_folded_queries=review_folded_queries)


def build_thinking_backend(
    teacher: TeacherBackend, *, tools, completion: bool = True, lookup_retry: bool = False,
    lookup_grounding: bool = True, efficient: bool = False,
    review_folded_queries: bool = False, expert_prompts: bool = False,
    protocol_feedback=None, record_protocol=None,
    record_completion=None, record_lookup=None, check_served_model,
) -> Backend:

    if protocol_feedback is not None:
        from .agent.agent_protocol_feedback import ProtocolFeedbackBackend

        teacher = ProtocolFeedbackBackend(teacher, protocol_feedback, record=record_protocol)
    backend = teacher
    if completion:
        backend = completion_backend(teacher, record_completion, check_served_model=check_served_model, efficient=efficient,
                                     expert_prompts=expert_prompts)
    if lookup_retry:
        backend = lookup_backend(backend, teacher, tools, record_lookup,
                                 check_served_model=check_served_model, grounding=lookup_grounding,
                                 review_read_probes=efficient, review_folded_queries=review_folded_queries,
                                 expert_prompts=expert_prompts)
    return backend
