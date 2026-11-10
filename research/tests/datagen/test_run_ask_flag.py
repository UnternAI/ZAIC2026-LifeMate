from __future__ import annotations

import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(TRI))

def load_tests(loader, tests, pattern):
    from _funcsuite import functions_as_suite
    tests.addTests(functions_as_suite(sys.modules[__name__]))
    return tests


from lifemate.agent import Agent, AgentConfig, Episode
from lifemate.prompt import RULE4_ALL_REQUIRED, RULE4_ONE_PARAM, system_prompt


def _parse(*extra: str):
    run = importlib.import_module("run")
    old = sys.argv
    sys.argv = ["run.py", "--root", str(ROOT), *extra]
    try:
        return run.parse_args()
    finally:
        sys.argv = old


def _system(rules: str, ask_all_required: bool) -> str:
    episode = Episode(item=ITEM, env=None, query="invented", texts={}, allowed=[])
    agent = Agent(None, {}, AgentConfig(rules=rules, ask_all_required=ask_all_required, fewshot_k=0))
    messages, _tools = agent.messages(episode)
    return messages[0]["content"]


def test_cli_flag_defaults_off_and_parse_accepts_it():
    assert _parse().ask_all_required is False
    assert _parse("--ask-all-required").ask_all_required is True
