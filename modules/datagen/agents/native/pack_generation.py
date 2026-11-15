from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import inspect
import re
from typing import Annotated, Generic, Literal, TypeVar

from pydantic import Field, JsonValue, model_validator

from modules.datagen.agents.native.writers import (
    AuthorResult, AuthorRound, DomainCard, WriterCtx, WriterError, run_author,
    write_appspec, write_requests, write_world,
)
from modules.datagen.contracts.episodes.gen import AppSpecGen, RequestGen, WorldGen
from modules.datagen.contracts.native import (
    ArtifactRef, Contract, Digest, GateResult, Nonempty, canonical_bytes, canonical_hash,
)
from modules.datagen.sources.curriculum.blueprint import Blueprint, FeedbackIssue
from modules.datagen.world.appspec import AppSpec, StyleKnobs


class AppGenerationInput(Contract):
    kind: Literal["appspec"] = "appspec"
    domain_card: DomainCard
    style: StyleKnobs
    suggested_id: Nonempty


class WorldGenerationInput(Contract):
    kind: Literal["world"] = "world"
    apps: Annotated[tuple[AppSpec, ...], Field(min_length=1)]
    persona: dict[str, JsonValue]
    now: Nonempty
    city: Nonempty


class ScenarioGenerationInput(Contract):


    kind: Literal["scenarios"] = "scenarios"
    blueprint: Blueprint
    persona: dict[str, JsonValue]
    n_variants: Annotated[int, Field(strict=True, ge=1)]
    registers: tuple[Literal["casual", "polite", "terse", "rambling"], ...]
    withheld: tuple[str, ...]


class QualifiedGenerationJob(Contract):


    kind: Literal["appspec", "world", "scenarios"]
    inputs: Annotated[AppGenerationInput | WorldGenerationInput | ScenarioGenerationInput,
                      Field(discriminator="kind")]
    origin: Literal["independent_design", "eligible_train_aggregate", "qualified_own_synthetic"]
    lineage: Nonempty
    qualification: GateResult
    checker_hash: Digest
    criteria_hash: Digest
    max_candidates: Annotated[int, Field(strict=True, ge=1, le=3)]
    input_hash: Digest

    @model_validator(mode="after")
    def exact_qualified_inputs(self):
        if self.kind != self.inputs.kind:
            raise ValueError("generation kind differs from typed inputs")
        if (self.qualification.status != "pass"
                or self.qualification.input_hash != canonical_hash(self.inputs)):
            raise ValueError("generation inputs lack exact passing qualification")
        if self.input_hash != canonical_hash(self.model_dump(mode="json", exclude={"input_hash"})):
            raise ValueError("generation job input hash mismatch")
        return self

    @property
    def scope(self) -> str:
        return f"generation/{self.input_hash}/{self.kind}"


T = TypeVar("T", AppSpecGen, WorldGen, RequestGen)
Check = Callable[[T], list[FeedbackIssue] | Awaitable[list[FeedbackIssue]]]


@dataclass(frozen=True)
class CompleteCandidateChecker(Generic[T]):


    checker_hash: str
    criteria_hash: str
    check: Check[T]


@dataclass(frozen=True)
class GenerationCandidate(Generic[T]):
    kind: str
    input_hash: str
    candidate: T | None
    author: AuthorResult
    input_ref: ArtifactRef
    candidate_ref: ArtifactRef | None
    history_ref: ArtifactRef
    status: Literal["candidate_only"] = "candidate_only"
    source_qualified: Literal[False] = False
    release_eligible: Literal[False] = False


async def _generate(job, ctx, *, expected_input_hash, check, kind, model, write):


    original = canonical_bytes(job)
    frozen = QualifiedGenerationJob.model_validate_json(original)
    if frozen.input_hash != expected_input_hash or frozen.kind != kind:
        raise ValueError("generation expected input hash or station kind differs")
    if (not isinstance(check, CompleteCandidateChecker)
            or (check.checker_hash, check.criteria_hash) != (frozen.checker_hash, frozen.criteria_hash)):
        raise ValueError("mandatory complete checker differs from frozen job")
    if (ctx.key != frozen.scope or ctx.case != "c2" or ctx.sent != 0
            or ctx.last_content is not None or ctx.recover_capture is not True):
        raise ValueError("fresh capture-recovering WriterCtx bound to exact job scope required")
    for ref in frozen.qualification.evidence_refs:
        raw = ctx.run.blobs.get(ref.sha256)
        if len(raw) != ref.size_bytes or canonical_hash(raw) != ref.sha256:
            raise ValueError("generation qualification evidence changed")

    input_ref = store(original, "generation-input")

    def guard():
        if canonical_bytes(job) != original or canonical_bytes(frozen) != original:
            raise ValueError("generation input packet changed during authoring")
        if ctx.key != frozen.scope or ctx.case != "c2" or ctx.recover_capture is not True:
            raise ValueError("generation writer scope changed during authoring")

    async def produce(feedback):
        guard()
        if ctx.sent >= frozen.max_candidates:
            raise ValueError("generation candidate budget exhausted")
        value = await write(frozen.inputs, feedback)
        guard()
        try:
            return model.model_validate_json(canonical_bytes(value))
        except (TypeError, ValueError) as error:
            raise WriterError([FeedbackIssue(code="generation_contract", message=str(error)[:800])]) from error

    async def checked(candidate):
        guard()
        before = canonical_bytes(candidate)
        issues = check.check(candidate)
        if inspect.isawaitable(issues):
            issues = await issues
        guard()
        if canonical_bytes(candidate) != before:
            raise ValueError("complete checker mutated the generated candidate")
        if not isinstance(issues, (list, tuple)) or any(not isinstance(i, FeedbackIssue) for i in issues):
            raise TypeError("complete checker must return explicit typed FeedbackIssue list")
        return list(issues)

    def record(entry: AuthorRound):
        guard()
        if entry.candidate is not None:
            store(canonical_bytes(entry.candidate), "generation-candidate")
        store({"input_hash": frozen.input_hash, "scope": frozen.scope,
               "author_only": True, "release_eligible": False, "round": entry},
              "generation-round")
        ctx.record_author_round(entry)

    author = await run_author(produce, checked, max_rounds=frozen.max_candidates, record=record)
    guard()
    candidate_ref = (store(canonical_bytes(author.out), "generation-candidate")
                     if author.out is not None else None)
    history_ref = store({
        "input_hash": frozen.input_hash, "scope": frozen.scope,
        "input_ref": input_ref, "candidate_ref": candidate_ref,
        "author_only": True, "release_eligible": False, "source_qualified": False,
        "checker_hash": frozen.checker_hash, "criteria_hash": frozen.criteria_hash,
        "rounds": author.history, "author_check_pass": author.ok,
        "stop_reason": author.stop_reason,
    }, "generation-history")
    return GenerationCandidate(frozen.kind, frozen.input_hash, author.out, author,
                               input_ref, candidate_ref, history_ref)


async def generate_appspec(job: QualifiedGenerationJob, ctx: WriterCtx, *,
                           expected_input_hash: str, check: CompleteCandidateChecker[AppSpecGen]
                           ) -> GenerationCandidate[AppSpecGen]:

    return await _generate(job, ctx, expected_input_hash=expected_input_hash, check=check,
        kind="appspec", model=AppSpecGen,
        write=lambda inputs, feedback: write_appspec(inputs.domain_card, inputs.style, ctx,
                                                    feedback, suggested_id=inputs.suggested_id))


async def generate_world(job: QualifiedGenerationJob, ctx: WriterCtx, *,
                         expected_input_hash: str, check: CompleteCandidateChecker[WorldGen]
                         ) -> GenerationCandidate[WorldGen]:

    return await _generate(job, ctx, expected_input_hash=expected_input_hash, check=check,
        kind="world", model=WorldGen,
        write=lambda inputs, feedback: write_world(inputs.apps, inputs.persona, inputs.now,
                                                   inputs.city, ctx, feedback))


async def generate_scenarios(job: QualifiedGenerationJob, ctx: WriterCtx, *,
                             expected_input_hash: str, check: CompleteCandidateChecker[RequestGen]
                             ) -> GenerationCandidate[RequestGen]:

    return await _generate(job, ctx, expected_input_hash=expected_input_hash, check=check,
        kind="scenarios", model=RequestGen,
        write=lambda inputs, feedback: write_requests(inputs.blueprint, inputs.persona,
            inputs.n_variants, ctx, feedback, registers=inputs.registers, withheld=inputs.withheld))
