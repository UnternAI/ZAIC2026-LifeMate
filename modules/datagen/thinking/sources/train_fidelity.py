from __future__ import annotations

import argparse
import collections
import json
from datetime import date
from pathlib import Path

from common.env import REPO_ROOT

from ..checks.fidelity import arg_kind, check_fidelity
from ..model.rules import FIDELITY_CURRENT_RULE
from .train_steps import MODEL, iter_call_steps, new_agent, request_pair, teacher_hint, write_packet

TEACHER_HINT = teacher_hint("Arguments", FIDELITY_CURRENT_RULE)


if __name__ == "__main__":
    raise SystemExit(main())
