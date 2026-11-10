import hashlib
import json
import os
from pathlib import Path
import sys
import uuid
import sqlite3
from decimal import Decimal
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]


from prepare_fixed import prepare
SOURCE = prepare()


if __name__ == "__main__":
    raise SystemExit(main())
