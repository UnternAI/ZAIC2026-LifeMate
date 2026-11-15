from __future__ import annotations
import argparse
import asyncio
import json
from pathlib import Path
import yaml
from modules.datagen.contracts.authored_batch import BatchSpec
from modules.datagen.pipelines.authored_batch.workflow import AuthoredBatchWorkflow, STAGES


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--spec', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--until', choices=STAGES, default='handover')
    p.add_argument('--from', dest='from_stage', choices=STAGES, default='package')
    p.add_argument('--width', type=int)
    return p


async def run(args):
    spec = BatchSpec.model_validate(yaml.safe_load(args.spec.read_text()))
    if args.width is not None:
        spec = BatchSpec.model_validate({**spec.model_dump(), 'width': args.width})
    workflow = AuthoredBatchWorkflow(spec, args.out, until=args.until, from_stage=args.from_stage)
    try:
        result = await workflow.run()
        print(result.model_dump_json(indent=2))
        return 2 if result.incomplete or (result.leak_gate and result.leak_gate.status != 'pass') else 0
    finally:
        await workflow.aclose()


def main():
    return asyncio.run(run(parser().parse_args()))


if __name__ == '__main__':
    raise SystemExit(main())
