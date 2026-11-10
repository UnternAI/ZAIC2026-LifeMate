import hashlib
import json
import os
from pathlib import Path
import sys
import uuid
from decimal import Decimal
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]


SOURCE = RUNTIME / "source" / REV


if __name__ == "__main__":
    raise SystemExit(main())
