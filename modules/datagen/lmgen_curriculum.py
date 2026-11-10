from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from lmgen.cases.base import Rejection, plan_row
from lmgen.cases.c2_synth import Family, SynthApps, _atomic_write, act_twin_cell
from lmgen.commands.run import build_ctx
from lmgen.config import load_config
from lmgen.orchestrate.runner import run_case
from lmgen.orchestrate.workflow import SlotWorkflow
from lmgen.plan.cells import Cell
from lmgen.world.compile import compile_app

from . import completion_curriculum as policy
from . import lmgen_workflow_seed
from .lmgen_critic_visibility import critique_with_observations


class CurriculumSource(SynthApps):


    critic_for = staticmethod(critique_with_observations)
    spoken_literals = False

    @staticmethod
    def _seed(family):
        return lmgen_workflow_seed.WorkflowSeed.from_card(family.cards[0], int(family.family_id[1:]))

    async def _author_family(self, ctx, family):
        if len(family.cards) != 1:
            raise ValueError("this source requires one distinct app per family")
        seed = self._seed(family)
        spec = seed.schema(family.styles[0], spoken_literals=self.spoken_literals)
        if spec.id in ctx.rt.train_app_ids or self._deny(ctx).hit(spec.id) or spec.id in self._owner:
            return Rejection(("family:app_identity_clash",))
        app = compile_app(spec, ctx.rt.zt)
        ctx.rt.register([app])
        self._owner[spec.id] = family.family_id
        _atomic_write(ctx.run.apps / spec.id / "appspec.json", spec.model_dump(mode="json"))
        _atomic_write(ctx.run.apps / spec.id / "catalog.json", {"apps": [app.catalog_entry]})
        _atomic_write(self._index_path(ctx, family.family_id), {"apps": [spec.id], "worlds": {}})
        return Family(family, [app])

    async def _world(self, ctx, fam, w):
        if w not in fam.worlds:
            city, profile, now = self._world_inputs(fam.plan, w, ctx.recipe.digest())
            seed = self._seed(fam.plan)
            out = {}
            fixed = {"city": city, "user_profile": profile, "current_time": now}
            problems = self._world_issues(ctx, fam, seed.world(city, profile, now), fixed, w, out)
            if problems:
                return Rejection(tuple(f"world:{problem.code}" for problem in problems))
            world = out["world"]
            fam.worlds[w] = world
            path = self._index_path(ctx, fam.plan.family_id)
            doc = json.loads(path.read_text(encoding="utf-8"))
            doc["worlds"][str(w)] = ctx.blobs.put(world.model_dump(mode="json"), "world").sha256
            _atomic_write(path, doc)
        return fam.worlds[w]

    def plan(self, ctx, pilot):
        if "noise" not in ctx.asr:
            raise ValueError("curriculum requires the fitted train-only ASR channel")
        families = self.family_plans(ctx)
        if not {family.dev_synth for family in families.values()} == {False, True}:
            raise ValueError("curriculum needs separate training and development app families")
        rows = []
        for family in families.values():
            for index, kind in enumerate(policy.BATCH):
                cell = Cell(
                    behaviour=kind.behaviour, reads_before_write=kind.reads, writes=kind.writes,
                    provenance=frozenset({"result"} if kind.name == "commit" else ()),
                    phenomena=frozenset({"N1"} if kind.name == "multi_task" else ()),
                    history="none", multi_app=False, ask_kind=kind.ask_kind,
                    empty_kind="no_capability" if kind.behaviour == "empty" else None,
                )
                rows.append(plan_row(ctx, self.kind, cell.key(), f"{family.family_id}.w0.b{index}",
                                     ("text", "asr")))
        if pilot is not None and pilot != len(rows):
            raise ValueError("partial pilot would change the frozen type and app-family coverage")
        return rows

    async def _blueprints(self, ctx, slot, fam, world, cell, installed):
        index = int(slot.source_ref.rsplit(".b", 1)[1])
        kind = policy.BATCH[index]
        seed = self._seed(fam.plan)
        twin = cell.behaviour == "ask"
        writer_cell = act_twin_cell(cell) if twin else cell
        main = fam.apps[0].spec.id
        accepted = {}
        problems = self._bp_issues(
            ctx, seed.blueprint(kind.name), writer_cell, world, installed, main,
            cell if twin else None, accepted,
        )
        if problems:
            return Rejection(tuple(f"blueprint:{problem.code}" for problem in problems))
        authored = accepted["authored"]
        effects = {f"{app.id}.{tool.name}": tool.effect for app in fam.specs for tool in app.tools}
        reason = policy.completion_issue(kind.name, authored[0].bp.calls, effects)
        if reason:
            return Rejection((f"blueprint:{reason}",))
        return authored

    async def _requests(self, ctx, slot, fam, world, authored, installed, pair_ids):
        if authored.reference_target is not None:
            exact = self._seed(fam.plan).reference_request(authored.cell.behaviour == "ask")
            blueprint = authored.bp.model_copy(update={
                "intent_en": f'Use the exact Vietnamese utterance "{exact}" with no additional words.',
            })
            authored = replace(authored, bp=blueprint)
        return await super()._requests(ctx, slot, fam, world, authored, installed, pair_ids)


def main(source_class=CurriculumSource, *, source_files=()):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", "-c", action="append", type=Path, required=True)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--parallel", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    if not args.plan and not getattr(SlotWorkflow, "source_critic_hook", False):
        parser.error("apply the pinned lmgen source-critic overlay before running this curriculum")
    cfg = load_config(*args.config)
    sources = (Path(__file__), Path(policy.__file__), Path(lmgen_workflow_seed.__file__),
               Path(__file__).with_name("lmgen_critic_visibility.py"), *source_files)
    digest = hashlib.sha256(b"".join(path.read_bytes() for path in sources)).hexdigest()
    name = f"{cfg.run.name}-{digest[:12]}" + ("-mock" if args.dry_run else "")
    cfg = cfg.model_copy(update={"run": cfg.run.model_copy(update={"name": name})})
    ctx = build_ctx(cfg, ["c2"], run_name=name, resume=args.resume, dry_run=args.dry_run,
                    env_file=args.env_file, providers=not args.plan)
    ctx.prompts = {
        **ctx.prompts,
        "teacher_solver": ctx.prompts["teacher_solver"] + "\n\n" + policy.TERMINAL_NOTE_INSTRUCTION,
    }
    try:
        source = source_class(cfg)
        rows = source.plan(ctx, cfg.run.pilot_slots)
        ctx.ledger.plan(rows)
        families = source.family_plans(ctx)
        print(json.dumps({
            "run": name,
            "recipe": ctx.recipe.digest(),
            "slots": len(rows),
            "types": getattr(source, "pair_types", [kind.name for kind in policy.BATCH]),
            "train_families": [fid for fid, family in families.items() if not family.dev_synth],
            "dev_families": [fid for fid, family in families.items() if family.dev_synth],
            "tracks": ["text", "asr"],
        }), flush=True)
        if args.plan:
            return 0
        result = asyncio.run(run_case(ctx, source, parallel=args.parallel))
        print(json.dumps(result, default=str))
        return int(bool(result["halted"] or result["stopped"]))
    finally:
        ctx.ledger.close()


if __name__ == "__main__":
    raise SystemExit(main())
