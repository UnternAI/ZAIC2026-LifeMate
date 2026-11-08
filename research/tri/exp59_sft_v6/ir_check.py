import argparse
import collections
import json
import re
import sys
from pathlib import Path

from lifemate.temporal_ir import resolve
from score_stress import ava


def norm(x):
    return (x or "").strip().rstrip(".").replace(" ", "T") if x else x


if __name__ == "__main__":
    main()
