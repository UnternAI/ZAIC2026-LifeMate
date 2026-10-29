import collections
import json
import sys


def avg(L):
    return round(sum(L) / len(L), 1) if L else None
