import random
from typing import Callable

from modules.datagen.contracts.adaptive import (
    CurriculumArm,
    CurriculumPolicy,
    PolicyComponents,
    ShadowReceipt,
    StrategyAssignment,
    ValidationPanel,
)
from modules.datagen.contracts.core import canonical_hash


def assign_strategy(
    *,
    assignment_id: str,
    policy: CurriculumPolicy,
    arms: tuple[CurriculumArm, ...],
    slots: tuple[str, ...],
    seed: int,
    verify_arm: Callable[[CurriculumArm], bool] | None = None,
) -> StrategyAssignment:
    policy = CurriculumPolicy.model_validate_json(policy.model_dump_json())
    arms = tuple(CurriculumArm.model_validate_json(a.model_dump_json()) for a in arms)
    if not arms or len({a.arm_id for a in arms}) != len(arms):
        raise ValueError("nonempty unique curriculum arms required")
    if any(
        a.attempts and (verify_arm is None or verify_arm(a) is not True) for a in arms
    ):
        raise ValueError("observed curriculum counts require a trusted audit owner")


    n = len(arms)
    reserved_slots = n * policy.minimum_slots_per_arm
    if reserved_slots > len(slots):
        raise ValueError("minimum slots per arm is infeasible for planned slots")
    if policy.coverage_floor * n > 1:
        raise ValueError("coverage floor is infeasible")
    probabilities = [1 / n] * n
    if policy.mode == "adaptive":

        yields = [
            a.audited_valid_nonredundant / a.attempts if a.attempts else 0 for a in arms
        ]
        total = sum(yields)
        exploitation = [y / total for y in yields] if total else [1 / n] * n
        mixed = [
            (1 - policy.exploration) * p + policy.exploration / n for p in exploitation
        ]
        remainder = 1 - n * policy.coverage_floor
        probabilities = [policy.coverage_floor + remainder * p for p in mixed]
    rng = random.Random(seed)
    selected = [arm.arm_id for arm in arms for _ in range(policy.minimum_slots_per_arm)]
    selected.extend(
        rng.choices(
            [a.arm_id for a in arms], probabilities, k=len(slots) - reserved_slots
        )
    )
    rng.shuffle(selected)
    return StrategyAssignment(
        assignment_id=assignment_id,
        policy=policy,
        seed=seed,
        slots=slots,
        arms=arms,
        probabilities=tuple(probabilities),
        selected_arms=tuple(selected),
    )


def compare_shadow(
    *,
    receipt_id: str,
    previous: PolicyComponents,
    proposed: PolicyComponents,
    selection_case_hashes: tuple[str, ...],
    panels: tuple[ValidationPanel, ...],
    verify_panel: Callable[[ValidationPanel], bool] | None = None,
) -> ShadowReceipt:
    previous = PolicyComponents.model_validate_json(previous.model_dump_json())
    proposed = PolicyComponents.model_validate_json(proposed.model_dump_json())
    panels = tuple(
        ValidationPanel.model_validate_json(p.model_dump_json()) for p in panels
    )
    changed = [
        name
        for name in PolicyComponents.model_fields
        if getattr(previous, name) != getattr(proposed, name)
    ]
    if len(changed) != 1 or changed[0] in {"checker", "budget"}:
        raise ValueError(
            "shadow update must change one component with the same checker and budget"
        )
    old_hash, new_hash = canonical_hash(previous), canonical_hash(proposed)


    reasons = []
    if verify_panel is None or not all(verify_panel(p) is True for p in panels):
        reasons.append("unverified_panel_owner")
    if len(panels) != 6:
        reasons.append("insufficient_independent_panels")
    else:
        seen_cases = set(selection_case_hashes)
        for offset, cohort in ((0, "stable"), (3, "fresh")):
            group = panels[offset : offset + 3]
            if tuple(p.panel_id for p in group) != (
                "static",
                "random",
                "candidate",
            ) or any(p.cohort != cohort for p in group):
                raise ValueError(
                    "ordered stable/fresh static/random/candidate panels required"
                )
            if group[2].strategy_hash != new_hash or group[0].strategy_hash != old_hash:
                raise ValueError("panel strategy binding differs")
            cases = set(group[0].case_hashes)
            if not cases.isdisjoint(seen_cases):
                raise ValueError("validation overlaps selection or another cohort")
            seen_cases.update(cases)
            if any(
                set(p.case_hashes) != cases
                or p.checker_hash != previous.checker
                or p.budget_hash != previous.budget
                for p in group
            ):
                raise ValueError(
                    "validation requires paired cases and identical checker/budget"
                )
            if len({p.attempted for p in group}) != 1:
                raise ValueError("validation attempted counts differ")
            if min(p.attempted for p in group) < 20:
                reasons.append("insufficient_panel_evidence")
            if not all(p.hard_valid for p in group):
                reasons.append("hard_validity_failed")
            candidate = group[2]
            if candidate.regressions:
                reasons.append("candidate_regression")
            if candidate.valid_nonredundant <= max(
                p.valid_nonredundant for p in group[:2]
            ):
                reasons.append("no_audited_yield_gain")
            candidate_strata = {s.stratum: s for s in candidate.strata}
            for baseline in group[:2]:
                if {s.stratum for s in baseline.strata} != set(candidate_strata):
                    raise ValueError("paired validation strata differ")
                for stratum in baseline.strata:
                    other = candidate_strata[stratum.stratum]
                    if other.attempted != stratum.attempted:
                        raise ValueError("paired stratum counts differ")
                    if other.valid_nonredundant < stratum.valid_nonredundant:
                        reasons.append("stratum_regression")
    promote = not reasons
    return ShadowReceipt(
        receipt_id=receipt_id,
        previous=previous,
        proposed=proposed,
        selection_case_hashes=selection_case_hashes,
        panels=panels,
        decision="promote" if promote else "rollback",
        active_strategy_hash=new_hash if promote else old_hash,
        reasons=tuple(dict.fromkeys(reasons))
        if reasons
        else tuple(["audited_proxy_gain_only"]),
    )
