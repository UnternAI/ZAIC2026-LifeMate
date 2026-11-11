from __future__ import annotations

from copy import copy
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from modules.datagen.runtime.episode.backends import Backend; from modules.datagen.runtime.episode.backends import TeacherBackend

RETRY_RESAMPLE_OFFSET = 1000
LOOKUP_RESAMPLE_OFFSET = 2000
PROVENANCE_RESAMPLE_OFFSET = 3000


def completion_backend(teacher, record, *, check_served_model, efficient=False, expert_prompts=False,
                       semantic_boundaries=False, closing_coverage=False, tools=None):
    from modules.datagen.agents.completion import COMPLETION_RETRY_REMINDER; from modules.datagen.agents.completion import specialize_completion
    from modules.datagen.graphs.completion import CompletionBackend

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
                         **({"expert_prompts": True} if expert_prompts else {}),
                         **({"semantic_boundaries": True} if semantic_boundaries else {}),
                         **({"closing_coverage": True, "tools": tools} if closing_coverage else {}))
    return CompletionBackend(CheckedSolver(), specialist, retry, scope_id=teacher.attempt_id, record=record,
                             **({"semantic_boundaries": True} if semantic_boundaries else {}))


def lookup_backend(backend, teacher, tools, record, *, check_served_model, grounding=True, review_read_probes=False,
                   review_folded_queries=False, expert_prompts=False):
    from modules.datagen.runtime.providers.base import ProviderError
    from modules.datagen.contracts.episodes.work import ASK_TOOL

    from modules.datagen.agents.lookup import LookupRetryBackend; from modules.datagen.agents.lookup import LookupRetryUnavailable; from modules.datagen.agents.lookup import lookup_retry_suffix


    return LookupRetryBackend(backend, retry, tools=tools, ask_tool=ASK_TOOL, record=record, grounding=grounding,
                              review_read_probes=review_read_probes, review_folded_queries=review_folded_queries)


def provenance_backend(backend, teacher, checker, record, *, check_served_model):
    from modules.datagen.agents.provenance import ProvenanceBackend, provenance_retry_suffix

    async def retry(capture, prior, original, review, *, resample):
        fresh = copy(teacher)
        fresh.suffix = provenance_retry_suffix(teacher.suffix, review)
        decision = await fresh.decide(capture, prior, resample=resample + PROVENANCE_RESAMPLE_OFFSET)
        check_served_model(teacher.provider.profile.name, decision.served_model)
        return decision

    return ProvenanceBackend(backend, retry, checker=checker, record=record)


def build_thinking_backend(
    teacher: TeacherBackend, *, tools, completion: bool = True, lookup_retry: bool = False,
    lookup_grounding: bool = True, efficient: bool = False,
    review_folded_queries: bool = False, expert_prompts: bool = False,
    protocol_feedback=None, record_protocol=None,
    semantic_boundaries: bool = False, closing_coverage: bool = False,
    provenance_checker=None, record_provenance=None,
    record_completion=None, record_lookup=None, check_served_model,
) -> Backend:

    if (semantic_boundaries or closing_coverage) and not completion:
        raise ValueError("Completion-specific policies require completion=True")
    if protocol_feedback is not None:
        from modules.datagen.agents.protocol_feedback import ProtocolFeedbackBackend

        teacher = ProtocolFeedbackBackend(teacher, protocol_feedback, record=record_protocol)
    backend = teacher
    if completion:
        backend = completion_backend(teacher, record_completion, check_served_model=check_served_model, efficient=efficient,
                                     expert_prompts=expert_prompts, semantic_boundaries=semantic_boundaries,
                                     closing_coverage=closing_coverage, tools=tools)
    if lookup_retry:
        backend = lookup_backend(backend, teacher, tools, record_lookup,
                                 check_served_model=check_served_model, grounding=lookup_grounding,
                                 review_read_probes=efficient, review_folded_queries=review_folded_queries,
                                 expert_prompts=expert_prompts)
    if provenance_checker is not None:
        backend = provenance_backend(backend, teacher, provenance_checker, record_provenance,
                                     check_served_model=check_served_model)
    return backend
