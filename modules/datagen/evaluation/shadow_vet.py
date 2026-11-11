from __future__ import annotations

import asyncio
from collections import Counter

from modules.datagen.sources.base import load_case
from modules.datagen.runtime.episode.adapter import HarnessAgent
from modules.datagen.runtime.episode.adapter import tool_map_from_catalog
from modules.datagen.runtime.episode.backends import Decision
from modules.datagen.runtime.episode.backends import TeacherBackend
from modules.datagen.graphs.native_episode import DECISION_GATES
from modules.datagen.pipelines.native.ladder import load_rollout
from modules.datagen.pipelines.native.ladder import make_env
from modules.datagen.pipelines.native.ladder import solve_ctx

from modules.datagen.agents.skills import agent_for
from modules.datagen.evaluation.prompt_ab import CONTROL
from modules.datagen.evaluation.prompt_ab import TREATMENT
from modules.datagen.contracts.thinking import PromptVariant
from modules.datagen.contracts.thinking import ThinkingTask

MAX_POSITIVES_PER_GROUP = 2


def select_positives(slots):
    counts = Counter()
    selected = []
    for slot in slots:
        group = slot["group"]
        if counts[group] >= MAX_POSITIVES_PER_GROUP:
            continue
        candidates = [
            row
            for row in slot["rows"]
            if row["arm"] in (CONTROL, TREATMENT)
            and row["all_gates_pass"]
            and row["result"]["action_and_state"]
        ]
        for row in sorted(
            candidates,
            key=lambda row: (
                row["behaviour"] != "ask",
                row["arm"] != TREATMENT,
                row["track"] != "asr",
                row["case_id"],
            ),
        ):
            key = row["case_id"], row["track"]
            if key in {pair for pair, _, _ in selected}:
                continue
            selected.append((key, slot, row))
            counts[group] += 1
            if counts[group] == MAX_POSITIVES_PER_GROUP:
                break
    return selected
