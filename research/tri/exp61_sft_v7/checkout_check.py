import argparse
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
from make_gain_html import jl, klass, tools_of


def grp(name):
    s = name.split(".", 1)[-1]
    return [g for g, p in GROUPS.items() if re.search(p, s)]


if __name__ == "__main__":
    main()
