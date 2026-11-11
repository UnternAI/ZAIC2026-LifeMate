from __future__ import annotations

import argparse
import asyncio
import json
import os
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from modules.datagen.pipelines.operations import config_from_args
from modules.datagen.runtime.configuration import recipe_identity
from modules.datagen.runtime.native_episode import NativeRuntimeInputs
from modules.datagen.runtime.paths import run_layout
from modules.datagen.runtime.storage.episode_store.db import EpisodeJournal
from modules.datagen.runtime.providers.base import make_provider, profile_from_cfg
from modules.datagen.runtime.providers.probe import run_probe


PROBE_USD_CAP = Decimal("0.50")


@dataclass(frozen=True)
class ProbeSlot:


    plan_id: str
    seed: int
    case: str = "probe"
    cell_key: None = None
    source_ref: str = "invented-provider-probe"
    tracks: tuple[str, ...] = ("text",)
    priority: int = 0


def _validate_runtime(inputs, profile, slots, recipe, cap):
    if type(inputs) is not NativeRuntimeInputs:
        raise ValueError(
            "probe requires explicit reviewed NativeRuntimeInputs before any physical request"
        )
    if (
        inputs.plan.purpose != "diagnostic"
        or set(inputs.plan.planned_slot_ids) != {slot.plan_id for slot in slots}
        or inputs.plan.recipe.parameters.get("source_recipe_hash") != recipe.digest()
        or inputs.plan.cost_ceiling_usd > cap
    ):
        raise ValueError(
            "probe runtime must bind its exact diagnostic slots, source recipe and USD cap"
        )
    thinking = "enabled" if profile.thinking == "always_on" else profile.thinking
    required = {("native_tool", thinking)}
    required |= (
        {("structured_json", "disabled"), ("structured_json", "enabled")}
        if profile.thinking == "enabled"
        else {("structured_json", thinking)}
    )
    available = {
        (route.protocol, route.thinking)
        for route in inputs.profile_bindings
        if route.provider_name == profile.name
        and route.role == "solver"
        and route.effort == "low"
    }
    if not required <= available:
        raise ValueError(
            "probe runtime lacks reviewed profiles for every requested protocol/thinking mode"
        )


async def _probe(provider, n: int):
    try:
        return await run_probe(provider, n)
    finally:
        await provider.aclose()
