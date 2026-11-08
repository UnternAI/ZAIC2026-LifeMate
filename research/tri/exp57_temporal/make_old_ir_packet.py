from __future__ import annotations

import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from lifemate.agent import Agent, AgentConfig
from lifemate.asr import load_cache
from lifemate.data import load_catalog, load_split
from lifemate.spoken import to_spoken
from make_packet import QTY_HINT
from queg_more import pclass, walk
from teacher_think_check import CALL, PARAM
from teacher_r3 import TEACHER_IR


if __name__ == "__main__":
    main()
