from __future__ import annotations

import argparse
from collections import Counter; from collections import defaultdict
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from modules.datagen.checks.teacher import GoldCall; from modules.datagen.checks.teacher import TeacherSelectionReference; from modules.datagen.checks.teacher import grade_teacher_response
from modules.datagen.sources.packets import later_gold_for


def jl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def parsed(response):
    msg = ((response or {}).get('choices') or [{}])[0].get('message') or {}
    return {'content': msg.get('content'), 'reasoning_content': msg.get('reasoning_content'),
            'tool_calls': msg.get('tool_calls') or []}


if __name__ == '__main__':
    main()
