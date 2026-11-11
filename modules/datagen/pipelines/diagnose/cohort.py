from pathlib import Path
from modules.datagen.contracts.diagnostic import DiagnosticCohort, DiagnosticComparison
from modules.datagen.pipelines.native.workflow import (
    Authored,
    Preflighted,
    SlotPlanned,
    SlotWorkflow,
)


def eligible_units(prepared):
    dropped = prepared.dropped if isinstance(prepared, Preflighted) else prepared.units
    return (
        list(prepared.units) if isinstance(prepared, Preflighted) else [],
        [reason for unit in dropped for reason in unit.reasons],
    )


async def frozen_preflight(ctx, source, slots):
    standard = SlotWorkflow(ctx, source)
    prepared = {}
    for slot in slots:
        authored = await standard.author(SlotPlanned(slot=slot))
        if not isinstance(authored, Authored):
            raise ValueError(
                f"paired slot could not be authored: {slot.source_ref}: {authored.reasons}"
            )
        preflighted = await standard.preflight(authored)
        units, _ = eligible_units(preflighted)
        source.validate_preflight(slot, units)
        ctx.ledger.set_slot(
            slot.plan_id,
            "authored",
            diagnostic_units={
                "slot": slot.source_ref,
                "group": source.group_for(slot),
                "cohort": source.condition_for(slot)
                if hasattr(source, "condition_for")
                else "new_simulation",
                "planned_units": len(authored.cases) * len(slot.tracks),
                "eligible_units": len(units),
                "preflight_rejections": eligible_units(preflighted)[1],
            },
        )
        prepared[slot.plan_id] = (authored, preflighted)
    return prepared


def build_source(cfg, recipe):

    cohort = recipe.cohort
    if cohort == DiagnosticCohort.NATIVE_ASR:
        from modules.datagen.sources.frozen_native import FrozenNativeCohort

        source = FrozenNativeCohort(cfg, recipe.frozen_run)
    elif cohort == DiagnosticCohort.FROZEN_COMPLETION:
        from modules.datagen.sources.frozen import FrozenCompletionCohort

        source = FrozenCompletionCohort(cfg, recipe.frozen_run)
    elif cohort == DiagnosticCohort.FROZEN_THINKING:
        from modules.datagen.sources.frozen import FrozenThinkingCohort, SourcedCase

        selections = {}
        for challenge in recipe.challenges:
            key = (
                challenge.run_root.resolve(),
                challenge.plan_id,
                challenge.track,
                challenge.group,
            )
            selections.setdefault(key, []).append(challenge.case_id)
        additions = tuple(
            SourcedCase.from_ids(
                root, plan, ids, track, group, assets_root=recipe.challenge_assets
            )
            for (root, plan, track, group), ids in selections.items()
        )
        source = FrozenThinkingCohort(
            cfg,
            recipe.frozen_run,
            expected_units=recipe.expected_units or 20,
            additional_cases=additions,
            prompt_ab=recipe.comparison != DiagnosticComparison.THINKING,
        )
    elif cohort == DiagnosticCohort.COMPLETION:
        from modules.datagen.sources.synthetic.completion import (
            CompletionBoundarySource,
        )

        source = CompletionBoundarySource(cfg)
    elif cohort == DiagnosticCohort.CONFIRMATION:
        from modules.datagen.sources.synthetic.confirmation import (
            TargetedConfirmationSource,
        )

        source = TargetedConfirmationSource(cfg)
    else:
        from modules.datagen.sources.synthetic.targeted import TargetedRepairSource

        source = TargetedRepairSource(cfg)
    if recipe.frozen_run is not None and recipe.expected_units is not None:

        actual = len(
            source.primary_keys
            if cohort == DiagnosticCohort.FROZEN_THINKING
            else source.expected_keys
        )
        if actual != recipe.expected_units:
            raise ValueError(
                f"frozen eligible cohort changed: expected {recipe.expected_units}, found {actual}"
            )
    return source, source.digest() if recipe.frozen_run is not None else None
