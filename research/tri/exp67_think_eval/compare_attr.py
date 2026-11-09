import argparse
import collections
import json


def load(p):
    return {d["id"]: d for d in map(json.loads, open(p, encoding="utf-8"))}


if __name__ == "__main__":
    main()
