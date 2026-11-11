from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

from modules.datagen.contracts.episodes.work import ASK_TOOL
from modules.datagen.sources.curriculum.splits import gold_apps
from modules.datagen.sources.sft_all_steps import request
from modules.datagen.sources.train_steps import (
    behaviour,
    new_agent,
    to_openai,
    user_texts,
    write_packet,
)
from modules.agent.v75.prompt import dump_result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    print(
        json.dumps(
            prepare(args.selection, args.labels, args.out), ensure_ascii=False, indent=2
        )
    )
    return 0
