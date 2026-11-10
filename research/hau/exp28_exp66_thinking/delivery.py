from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]

from run import read, dump
from verify_export import main as verify


if __name__ == '__main__':
    main()
