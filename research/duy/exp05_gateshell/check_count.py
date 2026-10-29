from __future__ import annotations

import argparse

import gs_common
from gs_common import holdout0_ids

from common.env import load_catalog, load_samples, new_env
from tau2.data_model.message import AssistantMessage
from tau2.utils.llm_utils import generate, to_litellm_messages

import budget
from gs_episode import run_episode_gs


class FirstTurn:


    def __init__(self):
        self.messages = self.tools = None

    def __call__(self, messages, tools):
        if self.messages is None:
            self.messages, self.tools = messages, tools
        return AssistantMessage(role="assistant", content="Xong.", cost=0.0)


if __name__ == "__main__":
    main()
