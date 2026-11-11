from __future__ import annotations
import argparse
import asyncio
from decimal import Decimal
import json
from pathlib import Path
import sys
from modules.datagen.contracts.recipes import capabilities
from modules.datagen.contracts.recipes import load_recipe
from modules.datagen.contracts.core import RecipeIdentity
from modules.datagen.contracts.core import RunPlan
from modules.datagen.contracts.core import canonical_bytes
from modules.datagen.contracts.core import canonical_hash


def apply_ceiling_overrides(recipe, *, requests=None, tokens=None, usd=None):
    overrides = {
        k: v
        for k, v in dict(requests=requests, tokens=tokens, usd=usd).items()
        if v is not None
    }
    if not overrides:
        return recipe
    return type(recipe).model_validate(
        {
            **recipe.model_dump(mode="python"),
            "ceilings": {**recipe.ceilings.model_dump(mode="python"), **overrides},
        }
    )


def archive_command(args, recipe):
    from modules.datagen.runtime.storage.archive import RunArchive

    if args.run is None:
        raise ValueError("--run authoritative run path required")
    archive = RunArchive(args.run)
    if archive.plan.recipe.parameters.get("configuration_hash") != recipe.digest:
        raise ValueError("archive recipe configuration differs from frozen plan")
    result = (
        archive.audit()
        if args.command == "audit"
        else archive.export(args.out).model_dump(mode="json")
    )
    if args.command == "audit":
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "audit.json").write_bytes(canonical_bytes(result) + b"\n")
    print(json.dumps(result, indent=2))
    return 0


def execute_recipe(args, recipe, *, runtime_factory=None, report_factory=None):
    from modules.datagen.contracts.recipes import require_finite_ceilings
    from modules.datagen.runtime.composition import registered_factory

    if args.command in {"audit", "export"}:
        return archive_command(args, recipe)
    execute = bool(getattr(args, "execute", False))
    report = (report_factory or plan_report)(recipe, execute=execute)
    print(json.dumps(report, indent=2))
    if args.command == "prepare":
        raise ValueError("prepared episode sources require --inputs")
    if execute:
        require_finite_ceilings(recipe)
        composition = (runtime_factory or registered_factory(recipe.runtime_factory))(
            recipe, args.out
        )

        async def run_composition():
            try:
                return await run_supported(
                    workflow=composition.workflow,
                    plan=composition.plan,
                    cases=composition.cases,
                    renderer_pin=composition.renderer_pin,
                )
            finally:
                if hasattr(composition, "close"):
                    await composition.close()

        result = asyncio.run(run_composition())
        (args.out / "report.json").write_bytes(canonical_bytes(result) + b"\n")
        print(result.model_dump_json(indent=2))
    return 0
