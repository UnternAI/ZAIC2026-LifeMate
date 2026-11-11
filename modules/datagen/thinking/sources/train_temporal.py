from __future__ import annotations

import argparse
import collections
import json
from datetime import date
from pathlib import Path

from common.env import REPO_ROOT

from ..checks.temporal import check_temporal
from ..model.rules import TEMPORAL_CURRENT_RULE, TEMPORAL_HINT_CLOSING, TEMPORAL_HINT_TITLE
from .train_steps import MODEL, iter_call_steps, new_agent, request_pair, visible_text, write_packet

TEACHER_HINT = f"\n\n# {TEMPORAL_HINT_TITLE}\n{TEMPORAL_CURRENT_RULE}\n{TEMPORAL_HINT_CLOSING}"


if __name__ == "__main__":
    raise SystemExit(main())
