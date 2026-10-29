import collections
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from common.env import load_catalog
from common.scoring import call_match

ASK = "sys.ask_missing_info"
cat = load_catalog("train")
kind = lambda c: "ask" if c["name"] == ASK else cat.get(c["name"], {}).get("kind", "?")
writes = lambda cs: [c for c in cs if kind(c) == "write"]
reads = lambda cs: [c for c in cs if kind(c) == "read"]


main()
