from __future__ import annotations
import argparse
import asyncio
from decimal import Decimal
import json
from pathlib import Path
import sys
from .config import capabilities, load_recipe
from .models import RecipeIdentity, RunPlan, canonical_bytes, canonical_hash


def apply_ceiling_overrides(recipe, *, requests=None, tokens=None, usd=None):
    overrides={k:v for k,v in dict(requests=requests,tokens=tokens,usd=usd).items() if v is not None}
    if not overrides:return recipe
    return type(recipe).model_validate({**recipe.model_dump(mode='python'),
        'ceilings':{**recipe.ceilings.model_dump(mode='python'),**overrides}})


def main(argv=None, *, runtime_factory=None, report_factory=None):
    arguments=list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == 'thinking':
        from .thinking.cli import main as thinking_main
        return thinking_main(arguments[1:])

    recipe_arg = next((arguments[i + 1] for i, value in enumerate(arguments[:-1]) if value == '--recipe'), None)
    recipe_arg = recipe_arg or next((value.split('=', 1)[1] for value in arguments if value.startswith('--recipe=')), None)
    if recipe_arg is not None:
        from .job_config import is_job_recipe
        try:
            supplied_job = is_job_recipe(recipe_arg)
        except (ValueError, OSError) as exc:
            print(str(exc), file=sys.stderr); return 2
        if supplied_job:
            from .job_operator import main as job_main
            return job_main(arguments)
    if any(x=='--inputs' or x.startswith('--inputs=') for x in arguments) or (arguments and arguments[0]=='prepare'):
        from .operator import main as operator_main
        return operator_main(arguments)
    p=argparse.ArgumentParser(description='LifeMate datagen with thinking, planning, audit and gated export')
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('plan','run','audit','export'):
        s=sub.add_parser(name);s.add_argument('--recipe',required=True,type=Path);s.add_argument('--out',required=True,type=Path)
        s.add_argument('--run',type=Path)
        if name=='run':
            s.add_argument('--execute',action='store_true');s.add_argument('--requests',type=int);s.add_argument('--tokens',type=int);s.add_argument('--usd',type=Decimal)
    sub.add_parser('thinking', help='Thinking generation and paired episode review')
    args=p.parse_args(argv)
    try:
        recipe=load_recipe(args.recipe)
        if args.command=='run':
            recipe=apply_ceiling_overrides(recipe,**{k:getattr(args,k) for k in ('requests','tokens','usd')})
        execute=getattr(args,'execute',False)
        if args.command in {'audit','export'}:
            if args.run is None:raise ValueError('--run authoritative run path required')
            from .archive import RunArchive
            archive=RunArchive(args.run)
            if archive.plan.recipe.parameters.get('configuration_hash')!=recipe.digest:
                raise ValueError('archive recipe configuration differs from frozen plan')
            result=archive.audit() if args.command=='audit' else archive.export(args.out).model_dump(mode='json')
            if args.command=='audit':
                args.out.mkdir(parents=True,exist_ok=True)
                (args.out/'audit.json').write_bytes(canonical_bytes(result)+b'\n')
            print(json.dumps(result,indent=2));return 0
        report=(report_factory or plan_report)(recipe,execute=execute)
        if report_factory is None:
            args.out.mkdir(parents=True,exist_ok=True)
            (args.out/'plan.json').write_bytes(canonical_bytes(report)+b'\n')
            (args.out/'recipe.json').write_bytes(canonical_bytes(recipe)+b'\n')
            export_graphs(args.out)
        print(json.dumps(report,indent=2))
        if execute:
            from .config import require_finite_ceilings
            from .factory import registered_factory
            require_finite_ceilings(recipe)
            composition=(runtime_factory or registered_factory(recipe.runtime_factory))(recipe,args.out)
            async def execute_composition():
                try:
                    return await run_supported(workflow=composition.workflow,plan=composition.plan,
                        cases=composition.cases,renderer_pin=composition.renderer_pin)
                finally:
                    if hasattr(composition,'close'):await composition.close()
            result=asyncio.run(execute_composition())
            (args.out/'report.json').write_bytes(canonical_bytes(result)+b'\n')
            print(result.model_dump_json(indent=2))
        return 0
    except (ValueError,OSError) as exc:
        print(str(exc),file=sys.stderr);return 2

if __name__=='__main__':raise SystemExit(main())
