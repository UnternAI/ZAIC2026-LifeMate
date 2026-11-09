import argparse
import collections
import json
import re
from pathlib import Path


ASK = "sys.ask_missing_info"


def jl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


if __name__ == "__main__":
    main()
