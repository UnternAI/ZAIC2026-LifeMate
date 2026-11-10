from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path


from adapter_validation import preflight_and_serve

BASE = "unsloth/Qwen3.5-4B"


HELPER = Path(__file__).resolve().parent / "adapter_validation.py"
TOKENIZER_HELPER = Path(__file__).resolve().parent / "tokenizer_pin.py"


if __name__ == "__main__":
    main()
