from __future__ import annotations
import argparse
import asyncio
from decimal import Decimal
import json
from pathlib import Path
import sys
from modules.datagen.pipelines.supplied.config import load_job_recipe
from modules.datagen.sources.job_inputs import admit_packets
from modules.datagen.sources.job_inputs import load_job_inputs
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash


def inspect_jobs(recipe, packets, *, suite, inputs_hash=None, input_error=None):
    blockers = []
    if input_error:
        blockers.append("inputs_not_admitted: " + input_error)
    if not packets:
        blockers.append("admitted_job_packets_missing")
    if suite.deployment_max_jobs is None:
        blockers.append("deployment_reviewed_finite_job_cap_missing")
    elif (
        type(suite.deployment_max_jobs) is not int
        or suite.deployment_max_jobs < 1
        or recipe.max_jobs > suite.deployment_max_jobs
    ):
        blockers.append("deployment_job_cap_exceeded_or_invalid")
    if len(packets) > recipe.max_jobs:
        blockers.append("manifest_job_cap_exceeded")
    if any(p.job_type != recipe.job_type for p in packets):
        blockers.append("packet_job_type_differs")
    if any(p.protocol != recipe.protocol for p in packets):
        blockers.append("packet_protocol_differs")
    if len({p.job_id for p in packets}) != len(packets):
        blockers.append("duplicate_job_identity")
    if recipe.job_type == "diagnostic" and (
        not recipe.diagnostic_arms
        or any(p.arm_id not in recipe.diagnostic_arms for p in packets)
    ):
        blockers.append("diagnostic_arm_contract_missing_or_different")
    assigned_ids = tuple(a.profile_id for a in recipe.profile_assignments) or (
        recipe.profile_id,
    )
    if any(profile_id not in suite.profile_ids for profile_id in assigned_ids):
        blockers.append("reviewed_profile_owner_missing")
    if suite.registry is None:
        blockers.append("reviewed_role_registry_missing")
    for p in packets:
        if suite.registry is not None:
            try:
                assignments = [
                    a
                    for a in recipe.profile_assignments
                    if a.role == p.role and a.arm_id == p.arm_id
                ]
                if recipe.profile_assignments:
                    if len(assignments) != 1:
                        raise ValueError("profile arm assignment absent")
                    expected_id = assignments[0].profile_id
                    profile = next(
                        v
                        for v in suite.registry.profiles
                        if v.profile_id == expected_id
                    )
                else:
                    expected_id = recipe.profile_id
                    profile = suite.registry.for_role(p.role)
                if (
                    profile.profile_id != expected_id
                    or p.role not in profile.permitted_roles
                    or p.protocol != profile.parameters.protocol
                    or recipe.job_type != profile.parameters.purpose
                ):
                    blockers.append("reviewed_profile_role_protocol_differs")
            except (ValueError, AttributeError, StopIteration):
                blockers.append("reviewed_profile_role_protocol_missing")
        if suite.checker_hashes.get(p.checker_id) != p.checker_hash:
            blockers.append("reviewed_checker_owner_missing:" + p.checker_id)
    if (
        not suite.consumer_contract_hash
        or recipe.consumer_contract != suite.consumer_contract_hash
        or any(
            p.expected_contract_hash != suite.consumer_contract_hash for p in packets
        )
    ):
        blockers.append("consumer_contract_owner_pin_missing_or_different")
    for key in ("requests", "tokens", "usd"):
        if getattr(recipe.ceilings, key) is None:
            blockers.append(key + "_ceiling_missing")
    for key in (
        "input_bound_factory",
        "token_bound_policy",
        "proof_owner",
        "plan_factory",
        "compose",
    ):
        if not callable(getattr(suite, key)):
            blockers.append("reviewed_" + key + "_missing")
    if suite.proof_owner is not None:

        reasons = suite.proof_owner(recipe, packets)
        if not isinstance(reasons, tuple) or any(
            not isinstance(r, str) or not r for r in reasons
        ):
            blockers.append("proof_owner_report_invalid")
        else:
            blockers.extend(reasons)
    return {
        "recipe_hash": recipe.digest,
        "suite_hash": suite.digest(),
        "inputs_hash": inputs_hash,
        "scope": "candidate_only",
        "job_type": recipe.job_type,
        "planned_jobs": len(packets),
        "planned_job_ids": [p.job_id for p in packets],
        "physical_requests": 0,
        "execute_ready": not blockers,
        "blockers": sorted(set(blockers)),
        "live_certified": False,
    }


def _verified_plan(recipe, packets, suite):
    from modules.datagen.contracts.jobs import JobRunPlan

    plan = JobRunPlan.model_validate(
        suite.plan_factory(recipe, packets).model_dump(mode="python")
    )
    if (
        plan.planned_slot_ids != tuple(p.job_id for p in packets)
        or plan.job_type != recipe.job_type
        or plan.policy != recipe.policy
        or plan.max_jobs != recipe.max_jobs
        or plan.profile_assignments != recipe.profile_assignments
        or plan.deployment_max_jobs != suite.deployment_max_jobs
        or plan.deployment_policy_hash != suite.digest()
        or plan.recipe.parameters.get("configuration_hash") != recipe.digest
        or plan.recipe.registry_hash != suite.registry.digest()
        or plan.request_ceiling != recipe.ceilings.requests
        or plan.token_ceiling != recipe.ceilings.tokens
        or plan.cost_ceiling_usd != recipe.ceilings.usd
    ):
        raise ValueError(
            "trusted job plan differs from admitted configuration or deployment authority"
        )
    return plan


async def execute_jobs(recipe, packets, out, *, suite, prepare_only=False):
    plan = _verified_plan(recipe, packets, suite)
    composition = suite.compose(plan, packets, out)
    try:
        if composition.plan != plan or composition.ledger.plan != plan:
            raise ValueError("job composition authoritative plan mismatch")

        for packet in packets:
            composition.ledger.put_artifact(canonical_bytes(packet))
        if prepare_only:
            return {
                "scope": "candidate_preparation",
                "plan_hash": plan.digest(),
                "physical_requests": 0,
            }
        return await composition.workflow.run(plan)
    finally:
        if hasattr(composition, "close"):
            await composition.close()
        else:
            composition.ledger.close()


def main(argv=None, *, owner_suite=None):
    parser = argparse.ArgumentParser(description="Maintained supplied candidate jobs")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "prepare", "run", "audit", "export"):
        p = sub.add_parser(name)
        p.add_argument("--recipe", required=True, type=Path)
        p.add_argument("--out", required=True, type=Path)
        if name in ("plan", "prepare", "run"):
            p.add_argument("--inputs", type=Path)
            for key, kind in (("requests", int), ("tokens", int), ("usd", Decimal)):
                p.add_argument("--" + key, type=kind)
        else:
            p.add_argument("--run", required=True, type=Path)
        if name == "run":
            p.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    return execute(args, owner_suite=owner_suite)


def execute(args, *, owner_suite=None, recipe_data=None):
    try:
        from modules.datagen.pipelines.bootstrap import apply_ceiling_overrides

        from modules.datagen.pipelines.supplied.config import JobRecipe

        recipe = (
            JobRecipe.model_validate(recipe_data)
            if recipe_data is not None
            else load_job_recipe(args.recipe)
        )
        if args.command in ("audit", "export"):
            from modules.datagen.runtime.storage.archive import RunArchive

            archive = RunArchive(args.run)
            if (
                archive.plan.recipe.parameters.get("configuration_hash")
                != recipe.digest
            ):
                raise ValueError(
                    "archive recipe configuration differs from frozen plan"
                )
            result = (
                archive.audit() if args.command == "audit" else archive.export(args.out)
            )
            print(
                json.dumps(
                    result
                    if isinstance(result, dict)
                    else result.model_dump(mode="json"),
                    indent=2,
                )
            )
            return 0
        recipe = apply_ceiling_overrides(
            recipe, **{k: getattr(args, k) for k in ("requests", "tokens", "usd")}
        )
        suite = owner_suite if owner_suite is not None else build_job_owner_suite()
        packets = ()
        inputs_hash = None
        error = None
        if args.inputs:
            try:
                inputs = load_job_inputs(args.inputs, suite=suite)
                inputs_hash = canonical_hash(inputs)
                packets = admit_packets(inputs, suite=suite)
            except (ValueError, OSError) as exc:
                error = str(exc)
        report = inspect_jobs(
            recipe, packets, suite=suite, inputs_hash=inputs_hash, input_error=error
        )
        execute = args.command == "run" and args.execute
        report.update(dry_run=not execute, execute_requested=execute)
        print(json.dumps(report, indent=2))
        if args.command == "plan" or (args.command == "run" and not execute):
            return 0
        if not report["execute_ready"]:
            raise ValueError(
                "job execution/preparation blocked: " + ", ".join(report["blockers"])
            )
        result = asyncio.run(
            execute_jobs(
                recipe,
                packets,
                args.out,
                suite=suite,
                prepare_only=args.command == "prepare",
            )
        )
        print(
            json.dumps(
                result if isinstance(result, dict) else result.model_dump(mode="json"),
                indent=2,
            )
        )
        return 0
    except (ValueError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
