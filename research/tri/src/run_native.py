from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.data import import_tool_env, load_catalog, load_jsonl, load_split
from lifemate.native import NativeAgent, function_schemas, initial_messages, raw


if __name__ == "__main__":
    main()
