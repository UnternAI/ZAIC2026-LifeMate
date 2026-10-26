from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lifemate.agent import Agent, AgentConfig
from lifemate.asr import load_cache, transcribe_split
from lifemate.data import import_tool_env, load_catalog, load_split
from lifemate.fewshot import FewShotBank


if __name__ == "__main__":
    main()
