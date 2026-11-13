from __future__ import annotations

import hashlib
from pathlib import Path

from modules.datagen.contracts.diagnostic import DiagnosticComparison
from modules.datagen.contracts.native import canonical_bytes
from modules.datagen.contracts.prompt_profiles import PromptExperiment
from modules.datagen.contracts.thinking import PromptVariant
import modules.datagen.evaluation.completion_ab as completion_ab

ARMS = ("baseline", "specialized_blind", "assisted")
TUNED_ASSISTED = "tuned_assisted"
PROFILE_VARIANTS = {
    completion_ab.PROFILE_PROTOCOL: PromptVariant.PROTOCOL,
    completion_ab.PROFILE_INDEPENDENT_WORK: PromptVariant.INDEPENDENT_WORK,
    completion_ab.PROFILE_COMPOSED: PromptVariant.COMPOSED,
}
_PROFILE_NAMES = {
    PromptExperiment(variant.value): name for name, variant in PROFILE_VARIANTS.items()
}


def comparison_arms(recipe):
    comparison = recipe.comparison
    if comparison == DiagnosticComparison.PROMPT:
        from modules.datagen.evaluation.prompt_ab import ARMS as prompt_arms

        return (*prompt_arms, TUNED_ASSISTED) if recipe.assisted else prompt_arms
    if comparison == DiagnosticComparison.PROMPT_PROFILES:
        return (
            completion_ab.FOLDED_TREATMENT,
            *(_PROFILE_NAMES[variant] for variant in recipe.profile_variants),
        )
    return {
        DiagnosticComparison.THINKING: ARMS,
        DiagnosticComparison.COMPLETION: completion_ab.ARMS,
        DiagnosticComparison.LOOKUP: completion_ab.LOOKUP_ARMS,
        DiagnosticComparison.LOOKUP_TUNED: completion_ab.LOOKUP_TUNED_ARMS,
        DiagnosticComparison.LOOKUP_GROUNDED: completion_ab.LOOKUP_GROUNDED_ARMS,
        DiagnosticComparison.EFFICIENCY: completion_ab.EFFICIENT_ARMS,
        DiagnosticComparison.INSIGHTS: completion_ab.INSIGHT_ARMS,
        DiagnosticComparison.PROTOCOL: completion_ab.PROTOCOL_ARMS,
    }[comparison]


def _measure_insight_requests(arms):
    return (
        arms in (completion_ab.INSIGHT_ARMS, completion_ab.PROTOCOL_ARMS)
        or bool(set(arms).intersection(PROFILE_VARIANTS))
        or set(arms) == {completion_ab.FOLDED_TREATMENT, completion_ab.EXPERT_TREATMENT}
    )


def source_fingerprint():

    package = Path(__file__).resolve().parents[2]
    return hashlib.sha256(
        canonical_bytes(
            {
                str(path.relative_to(package)): hashlib.sha256(
                    path.read_bytes()
                ).hexdigest()
                for path in sorted(
                    (
                        *package.rglob("*.py"),
                        *(package / "agents/native/prompts").glob("*.md"),
                        *(package / "agents/prompts").rglob("*.md"),
                        *(package / "agents/prompts").rglob("*.yaml"),
                        *(package / "agents/prompts").rglob("*.yml"),
                    )
                )
            }
        )
    ).hexdigest()


def diagnostic_identity(recipe, arms, source_sha, cohort_hash):
    return {
        "record_type": "diagnostic_identity.v1",
        "recipe": recipe.model_dump(mode="json"),
        "arms": list(arms),
        "source_sha256": source_sha,
        "cohort_sha256": cohort_hash,
    }


def diagnostic_run_name(cfg, recipe, source_sha, cohort_hash):
    frozen = f"-frozen-{cohort_hash[:8]}" if cohort_hash else ""
    identity = hashlib.sha256(
        canonical_bytes(
            diagnostic_identity(
                recipe,
                comparison_arms(recipe),
                source_sha,
                cohort_hash,
            )
        )
    ).hexdigest()
    return f"{cfg.run.name}-{source_sha[:12]}{frozen}-{recipe.comparison.value}-{identity[:12]}"
