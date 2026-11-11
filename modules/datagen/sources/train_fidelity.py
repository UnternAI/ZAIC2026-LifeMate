from __future__ import annotations

import argparse
import collections
import json
from datetime import date
from pathlib import Path

from common.env import REPO_ROOT

from modules.datagen.checks.thinking.fidelity import arg_kind; from modules.datagen.checks.thinking.fidelity import check_fidelity
from modules.datagen.checks.thinking.temporal import check_temporal
from modules.datagen.agents.prompts.rules import FIDELITY_CURRENT_RULE
from modules.datagen.sources.train_steps import MODEL; from modules.datagen.sources.train_steps import iter_call_steps; from modules.datagen.sources.train_steps import new_agent; from modules.datagen.sources.train_steps import request_pair; from modules.datagen.sources.train_steps import teacher_hint; from modules.datagen.sources.train_steps import visible_text; from modules.datagen.sources.train_steps import write_packet
from modules.datagen.sources.train_temporal import TEACHER_HINT as TEMPORAL_HINT

TEACHER_HINT = teacher_hint("Arguments", FIDELITY_CURRENT_RULE)

DATED_HINT = TEACHER_HINT + TEMPORAL_HINT
