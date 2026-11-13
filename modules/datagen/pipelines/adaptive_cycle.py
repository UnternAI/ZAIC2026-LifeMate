from pydantic import Field
from workflows import Workflow, step
from workflows.events import Event, StartEvent, StopEvent

from modules.datagen.contracts.adaptive import (
    CurriculumArm,
    CurriculumPolicy,
    FeedbackRecord,
    ShadowReceipt,
)
from modules.datagen.contracts.core import (
    Contract,
    Nonempty,
    canonical_bytes,
    canonical_hash,
)
from modules.datagen.evaluation.adaptive import assign_strategy


class LessonQuery(Contract):
    criterion: Nonempty
    pattern: Nonempty
    provenance: tuple[Nonempty, ...] = Field(min_length=1)
    exclude_case_hashes: tuple[str, ...] = ()


class AdaptiveCycleInput(Contract):
    batch_id: Nonempty
    feedback: tuple[FeedbackRecord, ...] = ()
    policy: CurriculumPolicy
    arms: tuple[CurriculumArm, ...] = Field(min_length=1)
    next_slots: tuple[Nonempty, ...] = Field(min_length=1, max_length=40)
    seed: int = Field(strict=True)
    queries: tuple[LessonQuery, ...] = Field(default=(), max_length=8)
    shadow: ShadowReceipt | None = None


class JournaledBatch(Event):
    value: AdaptiveCycleInput


class AdaptiveCycleWorkflow(Workflow):


    def __init__(self, *, store):
        super().__init__(timeout=None)
        self.store = store

    @step
    async def ingest(self, ev: StartEvent) -> JournaledBatch:
        value = AdaptiveCycleInput.model_validate(ev.value)
        for record in value.feedback:
            self.store.append(record)
        if value.shadow is not None:
            self.store.append(value.shadow)
        return JournaledBatch(value=value)
