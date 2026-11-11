from __future__ import annotations

import argparse
import collections
import json
from datetime import date
from pathlib import Path

from common.env import REPO_ROOT

from ..checks.temporal import check_temporal
from ..model.rules import TEMPORAL_CURRENT_RULE
from .train_steps import MODEL, iter_call_steps, new_agent, request_pair, teacher_hint, visible_text, write_packet

TEACHER_HINT = teacher_hint("Date/time", TEMPORAL_CURRENT_RULE)


if __name__ == "__main__":
    raise SystemExit(main())
