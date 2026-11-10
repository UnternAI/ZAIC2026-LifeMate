import collections, json, sys
from pathlib import Path


from analyze_policy import policy_class


tools = {t["name"]: t for app in _cat["apps"] for t in app["tools"]}
gold = {}


if __name__ == "__main__":
    main()
