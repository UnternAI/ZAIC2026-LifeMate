from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lifemate.agent import Agent, AgentConfig
from lifemate.data import load_catalog, load_split
from lifemate.fewshot import FewShotBank
from lifemate.llm import _ChatTemplate
from lifemate.prompt import dump_result


class TokenizerOnly(_ChatTemplate):
    def __init__(self, name: str):
        from transformers import AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(name)
        self.thinking = False


if __name__ == "__main__":
    main()
