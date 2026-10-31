from __future__ import annotations

import argparse
import json

import core_common as cc

from common.env import load_catalog, load_samples, new_env, zaic_tools
from lifemate import run_episode
from tau2.data_model.message import AssistantMessage


if __name__ == "__main__":
    main()
