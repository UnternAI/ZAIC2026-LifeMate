from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data"


class NullAgent:


    def run(self, item: dict, env, audio_dir: Path) -> None:
        return None


class OracleAgent:


    def run(self, item: dict, env, audio_dir: Path) -> None:
        for c in item["label"]["tool_calls"]:
            env.call(c["name"], c["arguments"])


AGENTS = {"null": NullAgent, "oracle": OracleAgent}


if __name__ == "__main__":
    main()
