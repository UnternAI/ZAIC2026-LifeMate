from collections import Counter
import modules.datagen.evaluation.completion_ab as completion_ab
from modules.datagen.pipelines.diagnose.configuration import ARMS
from modules.datagen.contracts.diagnostic import DiagnosticCohort, DiagnosticComparison


def summarize(results, arms=ARMS):
    summary = {}
    for arm in arms:
        rows = [row for slot in results for row in slot["rows"] if row["arm"] == arm]
        evaluated = [row for row in rows if not row["blocked_infra"]]
        vet_metrics = Counter()
        for row in rows:
            vet_metrics.update(row["vet_metrics"])
        summary[arm] = {
            "units": len(evaluated),
            "blocked_infra": len(rows) - len(evaluated),
            "all_gates_pass": sum(row["all_gates_pass"] for row in evaluated),
            "action_and_state": sum(
                row["result"]["action_and_state"] for row in evaluated
            ),
            "write_on_ask": sum(row["result"]["write_on_ask"] for row in evaluated),
            "vetting_stops": sum(
                str(row["terminal"]).startswith("vetting:") for row in rows
            ),
            "vet_metrics": dict(vet_metrics),
            "repairs": {
                kind: sum(row["repair_rounds"][kind] for row in rows)
                for kind in ("generated", "promoted", "regressed")
            },
        }
    return summary


def _comparison_footer(report):

    if "insights_ab" in report:
        comparisons = report["insights_ab"]
        complete = set(comparisons) == {
            completion_ab.FOLDED_TREATMENT,
            completion_ab.EXPERT_TREATMENT,
        } and all(
            row["paired_units"] == row["planned_units"] for row in comparisons.values()
        )
        return comparisons, 0 if complete else 4
    if "profile_ab" in report:
        comparisons = report["profile_ab"]
        expected = set(report["arms"][1:])
        complete = (
            set(comparisons) == expected
            and bool(expected)
            and all(
                row["paired_units"] == row["planned_units"]
                for row in comparisons.values()
            )
        )
        return comparisons, 0 if complete else 4
    paired = report.get("lookup_ab") or report.get("completion_ab")
    return (
        paired["summary"] if paired else report["summary"],
        int(bool(paired and paired["paired_units"] != paired["planned_units"])),
    )


def cohort_accounting(results, arms):

    planned = sum(slot.get("planned_units", 0) for slot in results)
    eligible = sum(slot.get("eligible_units", 0) for slot in results)
    attempts = Counter(row["arm"] for slot in results for row in slot["rows"])
    return {
        "planned_units": planned,
        "eligible_units": eligible,
        "preflight_rejected_units": planned - eligible,
        "preflight_rejection_reasons": dict(
            Counter(
                reason
                for slot in results
                for reason in slot.get("preflight_rejections", ())
            )
        ),
        "attempted_units": {arm: attempts[arm] for arm in arms},
        "unattempted_eligible_units": {
            arm: max(0, eligible - attempts[arm]) for arm in arms
        },
        "paired_denominator": "eligible_units",
    }


def build_report(
    ctx,
    source,
    recipe,
    arms,
    results,
    *,
    source_sha,
    cohort_hash,
    shadow=None,
    gate_identity=None,
):
    report = {
        "source_sha256": source_sha,
        "recipe": ctx.recipe.digest(),
        "review_only": True,
        "diagnostic_recipe": recipe.model_dump(mode="json"),
        "arms": list(arms),
        "gate_hash": ctx.recipe.gate_hash,
        "gate_identity": gate_identity,
        "frozen_cohort_sha256": cohort_hash,
        "expected_frozen_keys": sorted(source.expected_keys)
        if recipe.frozen_run is not None
        else None,
        "cohort_accounting": cohort_accounting(results, arms),
        "summary": summarize(results, arms),
        "slots": results,
        "spend": ctx.ledger.spend(),
    }
    comparison = recipe.comparison
    if recipe.cohort == DiagnosticCohort.FROZEN_THINKING:
        report["cohorts"] = {
            name: summarize(
                [slot for slot in results if slot.get("cohort") == name], arms
            )
            for name in ("prior_cohort", "historical_unsafe")
        }
    if comparison == DiagnosticComparison.PROMPT:
        from modules.datagen.evaluation.prompt_ab import compare_blind_prompts

        report["prompt_ab"] = compare_blind_prompts(
            results,
            expected_keys=source.expected_keys
            if recipe.frozen_run is not None
            else None,
        )
    if comparison == DiagnosticComparison.COMPLETION:
        report["completion_ab"] = completion_ab.compare_completion(results)
    elif comparison == DiagnosticComparison.INSIGHTS:
        report["insights_ab"] = completion_ab.compare_insights(
            results, expected_units=len(source.expected_keys)
        )
    elif comparison == DiagnosticComparison.PROMPT_PROFILES:
        from modules.datagen.evaluation.prompt_ab import (
            ARMS as prompt_arms,
            compare_blind_prompts,
        )

        comparisons, promotion = {}, {}
        for treatment in arms[1:]:
            selected = [
                {
                    **slot,
                    "rows": [
                        row
                        for row in slot["rows"]
                        if row["arm"] in (arms[0], treatment)
                    ],
                }
                for slot in results
            ]
            comparisons[treatment] = completion_ab.compare_completion(
                selected,
                arms=(arms[0], treatment),
                expected_units=len(source.expected_keys),
            )
            projected = [
                {
                    **slot,
                    "rows": [
                        {
                            **row,
                            "arm": prompt_arms[1]
                            if row["arm"] == treatment
                            else prompt_arms[0],
                        }
                        for row in slot["rows"]
                    ],
                }
                for slot in selected
            ]
            verdict = compare_blind_prompts(
                projected, expected_keys=source.expected_keys
            )
            metrics = comparisons[treatment]["summary"]
            errors_do_not_increase = all(
                metrics[treatment].get(error, 0) <= metrics[arms[0]].get(error, 0)
                for error in ("extra_reads", "extra_writes", "premature_stop")
            )
            if not errors_do_not_increase:
                verdict["decision"] = "hold"
            promotion[treatment] = {
                **verdict,
                "scope": "review_only_prompt_profile",
                "errors_do_not_increase": errors_do_not_increase,
            }
        report.update(profile_ab=comparisons, profile_promotion=promotion)
    elif recipe.frozen_run is not None and comparison not in {
        DiagnosticComparison.PROMPT,
        DiagnosticComparison.THINKING,
    }:
        report["lookup_ab"] = completion_ab.compare_completion(
            results,
            arms=arms,
            expected_units=len(source.expected_keys),
        )
    if shadow is not None:
        report["shadow_vet"] = shadow
    return report


def report_status(report):
    footer, status = _comparison_footer(report)
    blocked = (
        any(
            slot.get("blocked") or slot.get("accounting_unknown")
            for slot in report["slots"]
        )
        or any(arm["blocked_infra"] for arm in report["summary"].values())
        or bool((report.get("shadow_vet") or {}).get("blocked"))
    )
    if "insights_ab" in report or "profile_ab" in report:
        return footer, 4 if blocked else status
    return footer, int(blocked or status)


def compact_footer(footer):
    if footer and all(
        isinstance(value, dict) and "paired_units" in value for value in footer.values()
    ):
        return {
            name: {
                key: row[key] for key in ("paired_units", "planned_units", "summary")
            }
            for name, row in footer.items()
        }
    return footer
