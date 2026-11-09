from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
O = REPO / "outputs" / "duy_exp12"


ISO = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")


if __name__ == "__main__":
    main()
