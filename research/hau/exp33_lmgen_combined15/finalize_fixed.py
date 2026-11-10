from collections import Counter, defaultdict
from contextlib import ExitStack
from decimal import Decimal, ROUND_UP
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys

from summarize_fixed import BASE, ROOT, RUN, summarize


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    main()
