from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modules.datagen.sources.authored import known


if __name__ == "__main__":
    print(json.dumps(evidence(), ensure_ascii=False, indent=2))
