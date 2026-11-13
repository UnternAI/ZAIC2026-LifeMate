from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import inspect
from dataclasses import replace
from pathlib import Path

from modules.datagen.sources.base import Rejection
from modules.datagen.sources.base import plan_row
from modules.datagen.sources.synthetic.apps import Family
from modules.datagen.sources.synthetic.apps import SynthApps
from modules.datagen.sources.synthetic.apps import _atomic_write
from modules.datagen.sources.synthetic.apps import act_twin_cell
from modules.datagen.pipelines.operations.run import build_ctx
from modules.datagen.runtime.configuration import load_config
from modules.datagen.pipelines.native.runner import run_case
from modules.datagen.pipelines.native.workflow import SlotWorkflow
from modules.datagen.sources.curriculum.cells import Cell
from modules.datagen.world.compile import compile_app

import modules.datagen.sources.curriculum.policy as policy
import modules.datagen.sources.curriculum.seed as lmgen_workflow_seed
from modules.datagen.agents.critic_visibility import critique_with_observations


class CurriculumSource(SynthApps):


    critic_for = staticmethod(critique_with_observations)
    spoken_literals = False

    confirmed_duplicate = True

    def configure(self, ctx):

        prompt = ctx.prompts["teacher_solver"]
        if policy.TERMINAL_NOTE_INSTRUCTION not in prompt:
            ctx.prompts = {
                **ctx.prompts,
                "teacher_solver": f"{prompt}\n\n{policy.TERMINAL_NOTE_INSTRUCTION}",
            }

    @staticmethod
    def _seed(family):
        return lmgen_workflow_seed.WorkflowSeed.from_card(
            family.cards[0], int(family.family_id[1:])
        )
