import argparse
import collections
import json
import re
from pathlib import Path


def ids_in(obj):
    out = set()
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and (k == "id" or k.endswith("_id")):
                out.add(v)
            out |= ids_in(v)
    elif isinstance(obj, list):
        for v in obj:
            out |= ids_in(v)
    return out


if __name__ == "__main__":
    main()
