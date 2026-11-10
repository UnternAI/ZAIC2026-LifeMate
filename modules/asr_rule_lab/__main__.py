import argparse
import json
from pathlib import Path
import sys

from .provider import HTTPProvider, ReplayProvider
from .runner import run
from .schema import LabError, strict_json


if __name__ == "__main__":
    raise SystemExit(main())
