from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from lifemate.agent import Agent, AgentConfig
from lifemate.data import load_catalog, load_split, user_audio_paths
from lifemate.prompt import USER_SPEECH_NOTE
from lifemate.spoken import to_spoken
from lifemate.textnorm import norm


if __name__ == "__main__":
    main()
