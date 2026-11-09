import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from build_v7 import split, step_of


if __name__ == "__main__":
    main()
