import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from make_gain_html import jl, kind, tools_of


def main_line(q):
    m = re.search(r"main:\s*(.*)", q or "")
    return (m.group(1) if m else (q or "")).lower()


if __name__ == "__main__":
    main()
