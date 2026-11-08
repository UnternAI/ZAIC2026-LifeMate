import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys

import benchmark as bench
import suite
import token_report
import export_reasoning


def choose_cases(cases, excluded, seed):
    chosen = []
    for domain, *_ in suite.DOMAINS:
        for style in (0, 1):
            for behaviour in ('act', 'ask', 'empty'):
                found = next((case for case in cases if case['id'] not in excluded and
                    (case['domain'], case['schema_style'], case['behaviour']) == (domain, style, behaviour)), None)
                if found is None:
                    raise ValueError('Missing authored diagnostic stratum')
                chosen.append(found)
    random.Random(seed + 71).shuffle(chosen)
    return chosen
