from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parents[2]


if __name__ == '__main__':
    result = summarize()
    target = RUN / f"{result['phase']}_summary.json"
    target.write_text(json.dumps(result,indent=2)+'\n')
    print(target)
