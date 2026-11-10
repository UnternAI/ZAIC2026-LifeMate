from __future__ import annotations

import asyncio
from collections import Counter

from lmgen.cases.base import load_case
from lmgen.harness.adapter import HarnessAgent, tool_map_from_catalog
from lmgen.harness.backends import Decision, TeacherBackend
from lmgen.harness.loop import DECISION_GATES
from lmgen.orchestrate.ladder import load_rollout, make_env, solve_ctx

from modules.datagen.thinking.agents.teacher import ThinkingAgent
from modules.datagen.thinking.evaluation.prompt_ab import CONTROL, TREATMENT
from modules.datagen.thinking.agents.prompts import PromptVariant, ThinkingTask, criterion_ids

MAX_POSITIVES_PER_GROUP = 2


def select_positives(slots):
    counts = Counter()
    selected = []
    for slot in slots:
        group = slot["group"]
        if counts[group] >= MAX_POSITIVES_PER_GROUP:
            continue
        candidates = [
            row for row in slot["rows"] if row["arm"] in (CONTROL, TREATMENT)
            and row["all_gates_pass"] and row["result"]["action_and_state"]
        ]
        for row in sorted(candidates, key=lambda row: (
            row["behaviour"] != "ask", row["arm"] != TREATMENT, row["track"] != "asr", row["case_id"],
        )):
            key = row["case_id"], row["track"]
            if key in {pair for pair, _, _ in selected}:
                continue
            selected.append((key, slot, row))
            counts[group] += 1
            if counts[group] == MAX_POSITIVES_PER_GROUP:
                break
    return selected
