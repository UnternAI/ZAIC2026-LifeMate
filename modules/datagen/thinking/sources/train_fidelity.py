from __future__ import annotations

import argparse
import collections
import json
from datetime import date
from pathlib import Path

from common.env import REPO_ROOT

from ..checks.fidelity import arg_kind, check_fidelity
from ..checks.temporal import check_temporal
from ..model.rules import FIDELITY_CURRENT_RULE
from .train_steps import MODEL, iter_call_steps, new_agent, request_pair, teacher_hint, visible_text, write_packet
from .train_temporal import TEACHER_HINT as TEMPORAL_HINT

TEACHER_HINT = teacher_hint("Arguments", FIDELITY_CURRENT_RULE)

DATED_HINT = TEACHER_HINT + TEMPORAL_HINT


if __name__ == "__main__":
    raise SystemExit(main())
